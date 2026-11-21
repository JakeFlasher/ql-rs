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
pub fn evaluate_damodaran_rsm_country_risk_and_debt_modification<T: Real>(
    s: &DamodaranRsmCountryRiskAndDebtModSpec<T>,
) -> DamodaranRsmCountryRiskAndDebtModReport<T> {
    let net = s.sovereign_cds_spread - s.sovereign_default_drag_bps * T::from_f64(1e-4);
    let rel = s.emerging_equity_vol / s.emerging_govt_bond_vol.abs().max_val(T::from_f64(1e-12));
    let crp = net * rel;
    let lambda = s
        .firm_domestic_revenue_share
        .max_val(T::zero())
        .min_val(T::one());
    let ke = s.mature_market_erp + lambda * crp;
    let coverage =
        s.ebit_operating_income / s.annual_interest_expense.abs().max_val(T::from_f64(1e-12));
    let synth = net + T::from_f64(0.01) / (coverage.abs() + T::one());
    let r_fair = s.original_effective_interest_rate + synth;
    let mut pv = T::zero();
    let mut pv_fair = T::zero();
    for (cf, t) in s
        .modified_cashflows
        .iter()
        .zip(s.modified_payment_times.iter())
    {
        pv += *cf * (-s.original_effective_interest_rate * *t).exp();
        pv_fair += *cf * (-r_fair * *t).exp();
    }
    let denom = s
        .original_debt_carrying_value
        .abs()
        .max_val(T::from_f64(1e-12));
    let pct = (pv + s.modification_fees_paid - s.original_debt_carrying_value).abs() / denom;
    let substantial = pct >= T::from_f64(0.10);
    let gain = s.original_debt_carrying_value - pv_fair - s.modification_fees_paid;
    DamodaranRsmCountryRiskAndDebtModReport {
        net_sovereign_default_spread: net,
        relative_equity_to_bond_vol_multiplier: rel,
        country_risk_premium_crp: crp,
        firm_exposure_lambda: lambda,
        total_cost_of_equity_ke: ke,
        interest_coverage_ratio: coverage,
        synthetic_corporate_default_spread: synth,
        discounted_modified_debt_pv: pv,
        rsm_pv_percentage_change: pct,
        is_substantial_extinguishment_10pct: substantial,
        extinguishment_gain_or_loss: gain,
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
pub fn evaluate_fsb_finma_gsib_resolution_bail_in_waterfall<T: Real>(
    s: &FsbFinmaGsibResolutionBailInWaterfallSpec<T>,
) -> FsbFinmaGsibResolutionBailInWaterfallReport<T> {
    let pre_cet1 = s.pre_resolution_cet1.max_val(T::zero());
    let loss = (s.total_rwa * s.valuation_loss_shock).max_val(T::zero());
    let cet = loss.min_val(pre_cet1);
    let post_loss_cet1 = (pre_cet1 - cet).max_val(T::zero());
    let target_cet1 = (s.target_post_resolution_cet1_ratio * s.total_rwa).max_val(T::zero());
    let recap = (target_cet1 - post_loss_cet1).max_val(T::zero());
    let need = loss + recap;
    let rem1 = (need - cet).max_val(T::zero());
    let at1 = rem1.min_val(s.at1_principal.max_val(T::zero()));
    let rem2 = (rem1 - at1).max_val(T::zero());
    let tier2 = rem2.min_val(s.tier2_principal.max_val(T::zero()));
    let rem3 = (rem2 - tier2).max_val(T::zero());
    let senior = rem3.min_val(s.senior_tlac_principal.max_val(T::zero()));
    let senior_den = s.senior_tlac_principal.max_val(T::from_f64(1e-12));
    let res_rec = ((s.senior_tlac_principal - senior) / senior_den)
        .max_val(T::zero())
        .min_val(T::one());
    let ins_rec = (T::one() - s.liquidation_insolvency_haircut)
        .max_val(T::zero())
        .min_val(T::one());
    let ncwo = (ins_rec - res_rec).max_val(T::zero()) * s.senior_tlac_principal;
    let converted = at1 + tier2 + senior;
    let new_shares =
        converted / (T::one() - s.bail_in_conversion_discount).max_val(T::from_f64(1e-6));
    let owner = new_shares / (new_shares + s.existing_share_count.max_val(T::from_f64(1e-6)));
    let total_capacity = pre_cet1
        + s.at1_principal.max_val(T::zero())
        + s.tier2_principal.max_val(T::zero())
        + s.senior_tlac_principal.max_val(T::zero());
    let conservation = (need.min_val(total_capacity) - (cet + at1 + tier2 + senior)).abs();
    FsbFinmaGsibResolutionBailInWaterfallReport {
        total_loss_plus_recap_need: need,
        cet1_absorbed_loss: cet,
        at1_written_down_or_converted: at1,
        tier2_bailed_in: tier2,
        senior_tlac_bailed_in: senior,
        senior_tlac_resolution_recovery_rate: res_rec,
        senior_tlac_insolvency_counterfactual_recovery: ins_rec,
        ncwo_compensation_shortfall: ncwo,
        post_bail_in_creditor_ownership_share: owner,
        waterfall_conservation_error: conservation,
    }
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

// Analytic continuations on bounded dimensionless domains. Both derivatives
// are retained at zero; outside the local radius use expm1/log1p directly.
fn expm1_ratio<T: Real>(x: T) -> (T, T) {
    if x.val().abs() <= 0.5 {
        let mut e = T::one();
        let mut de = T::zero();
        for k in (2..=25).rev() {
            de = (e + x * de) / k as f64;
            e = T::one() + x * e / k as f64;
        }
        (e, de)
    } else {
        (
            x.exp_m1() / x,
            ((x - T::one()) * x.exp() + T::one()) / (x * x),
        )
    }
}
fn discrete_annuity<T: Real>(r: T, n: T) -> (T, T, T) {
    let (l, dl) = if r.val().abs() <= 1.0 / 32.0 {
        let mut l = T::from_f64(1.0 / 25.0);
        let mut dl = T::zero();
        for k in (1..25).rev() {
            dl = l + r * dl;
            l = r * l
                + if k % 2 == 0 {
                    -1.0 / k as f64
                } else {
                    1.0 / k as f64
                };
        }
        (l, dl)
    } else {
        (r.ln_1p() / r, (r / (r + 1.0) - r.ln_1p()) / (r * r))
    };
    let x = -n * r.ln_1p();
    let (e, de) = expm1_ratio(x);
    (n * l * e, n * (dl * e - n * l * de / (r + 1.0)), x.exp())
}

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
        || s.remaining_years.val() <= 0.0
        || s.modified_par.val() <= 0.0
        || s.modified_coupon_rate.val() < 0.0
    {
        return Err("invalid debt-modification inputs".into());
    }
    let (ann_orig, _, disc_orig) = discrete_annuity(s.original_effective_rate, s.remaining_years);
    let pv_orig = s.original_coupon_rate * s.original_par * ann_orig + s.original_par * disc_orig;
    let cash_pv = |r: T| {
        let (ann, _, disc) = discrete_annuity(r, s.remaining_years);
        s.modified_coupon_rate * s.modified_par * ann
            + s.modified_par * disc
            + s.lender_fee_paid
            + s.conversion_option_fv_change
    };
    let pv_modified = cash_pv(s.original_effective_rate);
    let n = s.remaining_years.val();
    let coupon = s.modified_coupon_rate.val() * s.modified_par.val();
    let par = s.modified_par.val();
    let fees = s.lender_fee_paid.val() + s.conversion_option_fv_change.val();
    let target = s.carrying_amount.val();
    if target <= fees {
        return Err("unidentifiable modified effective yield".into());
    }
    let residual = |r| {
        let (ann, _, disc) = discrete_annuity(r, n);
        coupon * ann + par * disc + fees - target
    };
    let lo = (-500.0 / n).max(-30.0).exp_m1();
    let mut hi = s.market_exit_yield.val().max(0.1);
    for _ in 0..64 {
        if residual(hi) <= 0.0 {
            break;
        }
        hi = 2.0 * hi + 1.0;
    }
    let root = ql_math::brent_solve(residual, lo, hi, 1e-13, 200).map_err(|e| e.to_string())?;
    if residual(root).abs() > 1e-9 * target.abs().max(1.0) {
        return Err("effective-yield residual exceeds tolerance".into());
    }
    let rr = T::from_f64(root);
    let (_, d_ann, disc) = discrete_annuity(rr, s.remaining_years);
    let slope = s.modified_coupon_rate * s.modified_par * d_ann
        - s.modified_par * s.remaining_years * disc / (rr + 1.0);
    let (aj, _, dj) = discrete_annuity(
        ql_ad::Dual2::<1>::variable(root, 0),
        ql_ad::Dual2::from_value(n),
    );
    let curvature = (aj * coupon + dj * par).d2[0][0];
    let r = ql_ad::try_ift_lift_1d(root, |r| cash_pv(r) - s.carrying_amount, slope, curvature)
        .map_err(|e| e.to_string())?;
    let pct = (pv_modified - pv_orig).abs() / pv_orig.abs().max_val(T::from_f64(1e-12));
    let weight = T::one() / (T::one() + (-(T::from_f64(50.0) * (pct - T::from_f64(0.10)))).exp());
    let report = RsmAsc470DebtModificationReport {
        pv_original_cashflows_at_orig_eir: pv_orig,
        pv_modified_cashflows_at_orig_eir: pv_modified,
        asc470_50_pv_difference_pct: pct,
        smooth_extinguishment_weight: weight,
        extinguishment_gain_or_loss: s.carrying_amount - pv_modified,
        prospective_modified_eir: r,
        tdr_creditor_concession_loss: (s.carrying_amount - pv_modified).max_val(T::zero()),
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
    {
        return Err("invalid or divergent structural-credit perpetuity");
    }
    let out = evaluate_duffie_singleton_leland_toft_capital_structure(s);
    if !out.total_levered_firm_value.all_lanes_finite()
        || !out.risky_debt_fair_value.all_lanes_finite()
    {
        Err("non-finite structural-credit perpetuity")
    } else {
        Ok(out)
    }
}

pub fn evaluate_duffie_singleton_leland_toft_capital_structure<T: Real>(
    s: &DuffieSingletonLelandToftSpec<T>,
) -> DuffieSingletonLelandToftReport<T> {
    let sig2 = s.asset_volatility * s.asset_volatility;
    let a = (s.risk_free_rate - s.asset_payout_rate - T::from_f64(0.5) * sig2) / sig2;
    let z = ((a * sig2) * (a * sig2) + T::from_f64(2.0) * s.risk_free_rate * sig2).sqrt() / sig2;
    let x = a + z;
    let vb = ((T::one() - s.corporate_tax_rate) * s.annual_coupon_c / s.risk_free_rate
        + s.debt_principal_p / s.rollover_maturity_t)
        / (T::one() + x);
    let p = (s.unlevered_asset_value / vb).pow(-x);
    let one_minus_p = T::one() - p;
    let ts = s.corporate_tax_rate * s.annual_coupon_c / s.risk_free_rate * one_minus_p;
    let bc = s.bankruptcy_cost_alpha * vb * p;
    let v = s.unlevered_asset_value + ts - bc;
    let d = s.annual_coupon_c / s.risk_free_rate * one_minus_p
        + (T::one() - s.bankruptcy_cost_alpha) * vb * p;
    DuffieSingletonLelandToftReport {
        characteristic_exponent_x: x,
        endogenous_default_boundary_vb: vb,
        arrow_debreu_default_pv: p,
        tax_shield_present_value: ts,
        bankruptcy_cost_present_value: bc,
        total_levered_firm_value: v,
        risky_debt_fair_value: d,
        endogenous_equity_value: v - d,
        structural_credit_spread_bps: (s.annual_coupon_c / d - s.risk_free_rate)
            * T::from_f64(10000.0),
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

fn evaluate_lando_jlt_markov_rating_migration_matmul4<T: Real>(
    a: &[[T; 4]; 4],
    b: &[[T; 4]; 4],
) -> [[T; 4]; 4] {
    std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            let mut s = T::zero();
            for k in 0..4 {
                s += a[i][k] * b[k][j];
            }
            s
        })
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
        spec.risk_premium_multiplier_pi,
    ];
    assert!(
        rates.iter().all(|r| r.val().is_finite() && r.val() >= 0.0)
            && spec.horizon_years.val().is_finite()
            && spec.horizon_years.val() >= 0.0
            && spec.risk_free_rate.val().is_finite()
            && (0.0..=1.0).contains(&spec.recovery_rate.val()),
        "migration requires finite nonnegative generator inputs/horizon and recovery in [0, 1]"
    );
    let pi = spec.risk_premium_multiplier_pi;
    let l01 = pi * spec.ig_to_hy_rate;
    let l03 = pi * spec.ig_to_default_rate;
    let l10 = pi * spec.hy_to_ig_rate;
    let l12 = pi * spec.hy_to_ccc_rate;
    let l13 = pi * spec.hy_to_default_rate;
    let l21 = pi * spec.ccc_to_hy_rate;
    let l23 = pi * spec.ccc_to_default_rate;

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
    let mat = spec.horizon_years;
    let norm = generator
        .iter()
        .map(|row| row.iter().map(|x| x.val().abs() * mat.val()).sum::<f64>())
        .fold(0.0_f64, f64::max);
    assert!(
        norm.is_finite(),
        "unrepresentable migration generator horizon"
    );
    let squarings = (norm.log2() + 2.0).ceil().max(0.0) as i32;
    let scale = mat * 2.0_f64.powi(-squarings);
    let a = generator.map(|row| row.map(|x| x * scale));
    let mut p_q = a;
    let mut term = a;
    for (i, row) in p_q.iter_mut().enumerate() {
        row[i] += T::one();
    }
    // The first Taylor term is B itself, avoiding a redundant I*B multiply.
    for m in 2..=12 {
        let next = evaluate_lando_jlt_markov_rating_migration_matmul4(&term, &a);
        for i in 0..4 {
            for j in 0..4 {
                term[i][j] = next[i][j] / m as f64;
                p_q[i][j] += term[i][j];
            }
        }
    }
    for _ in 0..squarings {
        p_q = evaluate_lando_jlt_markov_rating_migration_matmul4(&p_q, &p_q);
    }

    assert!(
        p_q.iter()
            .flatten()
            .all(|p| p.val().is_finite() && (0.0..=1.0 + 1e-12).contains(&p.val())),
        "unstable migration transition probabilities"
    );
    let mut max_err = T::zero();
    for row in &p_q {
        let row_sum = row
            .iter()
            .copied()
            .fold(T::zero(), |sum, value| sum + value);
        let d = T::one() - row_sum;
        let err_i = (d * d + T::from_f64(1e-30)).sqrt();
        max_err = max_err.max_val(err_i);
    }

    let df_rf = (-spec.risk_free_rate * mat).exp();
    let lgd = T::one() - spec.recovery_rate;
    // Sum live states rather than subtract default from one: with R=0 this
    // preserves tiny surviving bond values, including deep-default horizons.
    let risky_survival =
        |i: usize| p_q[i][0] + p_q[i][1] + p_q[i][2] + spec.recovery_rate * p_q[i][3];
    let surv_ig = risky_survival(0);
    let surv_hy = risky_survival(1);
    let surv_ccc = risky_survival(2);
    let b_ig = df_rf * surv_ig;
    let b_hy = df_rf * surv_hy;
    let b_ccc = df_rf * surv_ccc;
    let norm_q = generator
        .iter()
        .map(|row| row.iter().map(|x| x.val().abs()).sum::<f64>())
        .fold(0.0, f64::max)
        .max(1.0);
    let (s_ig_bps, s_hy_bps) = if mat.val().abs() * norm_q <= 1.0 / 16.0 {
        // Log-survival series in the dimensionless generator, not a fixed
        // time cutoff that becomes inaccurate for large intensities.
        let a = generator.map(|row| row.map(|x| x / norm_q));
        let mut power = a;
        let mut coeff = [[T::zero(); 2]; 26];
        let mut factorial = 1.0;
        for (n, row) in coeff.iter_mut().enumerate().skip(1) {
            factorial *= n as f64;
            for i in 0..2 {
                row[i] = -lgd * power[i][3] / factorial;
            }
            if n != 25 {
                power = evaluate_lando_jlt_markov_rating_migration_matmul4(&power, &a);
            }
        }
        let spread = |i: usize| {
            let mut log = [T::zero(); 26];
            for n in 1..=25 {
                let mut convolution = T::zero();
                for k in 1..n {
                    convolution += log[k] * coeff[n - k][i] * k as f64;
                }
                log[n] = coeff[n][i] - convolution / n as f64;
            }
            let mut out = log[25];
            for n in (1..25).rev() {
                out = out * (mat * norm_q) + log[n];
            }
            out * (-1e4 * norm_q)
        };
        (spread(0), spread(1))
    } else {
        let spread = |i: usize, survival: T| {
            let loss = lgd * p_q[i][3];
            let log = if loss.val() < 0.5 {
                (-loss).ln_1p()
            } else {
                survival.ln()
            };
            -log / mat * 1e4
        };
        (spread(0, surv_ig), spread(1, surv_hy))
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
        ig_to_hy_downgrade_price_loss: b_ig - b_hy,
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

// Entire phi1(z) = (exp(z)-1)/z, including stable second-order jets at zero.
fn recovery_phi1<T: Real>(z: T) -> T {
    if z.val().abs() < 1.0 {
        let mut sum = T::one();
        for n in (2..=24).rev() {
            sum = T::one() + z * sum / n as f64;
        }
        sum
    } else {
        (z.exp() - T::one()) / z
    }
}

/// Panics on invalid par, hazard, recovery, maturity or nonfinite inputs;
/// signed risk-free rates are admitted. Retains the legacy maturity floor.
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
    let mat = spec.maturity_years.max_val(T::from_f64(1e-6));

    let s_rmv = (T::one() - rec) * lam;
    let b_rmv = f * (-(r + s_rmv) * mat).exp();

    let surv = (-lam * mat).exp();
    let surv_rt = surv + rec * (T::one() - surv);
    let df_rf = (-r * mat).exp();
    let b_rt = f * df_rf * surv_rt;

    let r_plus_l = r + lam;
    let z = -r_plus_l * mat;
    let df_rl = z.exp();
    let annuity = mat * recovery_phi1(z);
    let b_rfv = f * df_rl + rec * f * lam * annuity;

    let bps = T::from_f64(1e4);
    let s_rmv_bps = s_rmv * bps;
    let s_rt_bps = -surv_rt.ln() / mat * bps;
    let s_rfv_bps = -(b_rfv / (f * df_rf)).ln() / mat * bps;

    let cpn_pv = f * spec.coupon_rate * annuity;

    SchonbucherLandoRecoveryConventionReport {
        rmv_zero_bond_price: b_rmv,
        rt_zero_bond_price: b_rt,
        rfv_zero_bond_price: b_rfv,
        rmv_implied_spread_bps: s_rmv_bps,
        rt_implied_spread_bps: s_rt_bps,
        rfv_implied_spread_bps: s_rfv_bps,
        rt_minus_rmv_jensen_wedge: b_rt - b_rmv,
        rfv_minus_rt_discounting_wedge: b_rfv - b_rt,
        rfv_coupon_bond_fair_value: b_rfv + cpn_pv,
    }
}
use ql_math::norm_cdf;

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

fn evaluate_duffie_lando_noisy_accounting_credit_spread_bc_surv_precomputed<T: Real>(
    x: T,
    inv_sig2: T,
    st: T,
    m_tau: T,
) -> T {
    let d1 = (x + m_tau) / st;
    let d2 = (-x + m_tau) / st;
    let exponent = (inv_sig2 * x).min_val(T::from_f64(20.0));
    (norm_cdf(d1) - exponent.exp() * norm_cdf(d2))
        .max_val(T::from_f64(1e-6))
        .min_val(T::from_f64(0.999999))
}

pub fn evaluate_duffie_lando_noisy_accounting_credit_spread<T: Real>(
    spec: &DuffieLandoNoisyCreditSpec<T>,
) -> DuffieLandoNoisyCreditReport<T> {
    let x_hat = spec.reported_log_distance_x_hat.max_val(T::from_f64(0.05));
    let x0 = spec.initial_log_distance_x0.max_val(T::from_f64(0.05));
    let sig = spec.asset_volatility_sigma.max_val(T::from_f64(0.05));
    let sig2 = sig * sig;
    let m = spec.risk_free_rate - spec.payout_rate_delta - T::from_f64(0.5) * sig2;
    let t0 = spec.report_age_t0.max_val(T::from_f64(0.05));
    let a = spec.accounting_noise_std_a.max_val(T::from_f64(0.02));
    let a2 = a * a;
    let tau = spec.horizon_tau.max_val(T::from_f64(0.1));
    let lgd = (T::one() - spec.recovery_rate).max_val(T::from_f64(0.05));

    let s2_tilde = (a2 * sig2 * t0) / (a2 + sig2 * t0);
    let s_tilde = s2_tilde.sqrt();
    let mu_tilde = s2_tilde * (x_hat / a2 + (x0 + m * t0) / (sig2 * t0));

    let grid_u = [-1.2, -0.6, 0.0, 0.6, 1.2];
    let inv_sig2 = T::from_f64(2.0) * m / sig2.max_val(T::from_f64(1e-6));
    let st = (sig * tau.sqrt()).max_val(T::from_f64(1e-6));
    let m_tau = m * tau;
    let two_x0_over_sig2_t0 = -T::from_f64(2.0) * x0 / (sig2 * t0);
    let mut w_sum = T::zero();
    let mut x_post = T::zero();
    let mut surv_noisy = T::zero();
    for grid_value in grid_u {
        let u = T::from_f64(grid_value);
        let xk = (mu_tilde + u * s_tilde).max_val(T::from_f64(0.04));
        let absorb = T::one() - (two_x0_over_sig2_t0 * xk).exp();
        let gauss = (-T::from_f64(0.5) * u * u).exp();
        let wk = xk * absorb * gauss;
        w_sum += wk;
        x_post += wk * xk;
        surv_noisy += wk
            * evaluate_duffie_lando_noisy_accounting_credit_spread_bc_surv_precomputed(
                xk, inv_sig2, st, m_tau,
            );
    }
    let w_denom = w_sum.max_val(T::from_f64(1e-12));
    let mean_x = x_post / w_denom;
    let s_dl = (surv_noisy / w_denom)
        .max_val(T::from_f64(1e-6))
        .min_val(T::from_f64(0.999999));

    let s_bc = evaluate_duffie_lando_noisy_accounting_credit_spread_bc_surv_precomputed(
        x_hat, inv_sig2, st, m_tau,
    );
    let bps = T::from_f64(1e4);
    let sp_bc = -((T::one() - lgd * (T::one() - s_bc)).ln()) / tau * bps;
    let opacity_add = (a2 / (mean_x * mean_x + s2_tilde)) * sig2 * lgd / tau * bps;
    let sp_dl =
        (-((T::one() - lgd * (T::one() - s_dl)).ln()) / tau * bps).max_val(sp_bc) + opacity_add;

    let intensity =
        T::from_f64(0.5) * sig2 * (-T::from_f64(0.5) * (mu_tilde * mu_tilde) / s2_tilde).exp()
            / (s_tilde * mean_x).max_val(T::from_f64(1e-6));

    DuffieLandoNoisyCreditReport {
        posterior_mean_distance: mean_x,
        noisy_accounting_survival_prob: s_dl,
        instantaneous_default_intensity: intensity,
        noisy_credit_spread_bps: sp_dl,
        transparent_black_cox_spread_bps: sp_bc,
        accounting_opacity_spread_premium_bps: sp_dl - sp_bc,
    }
}
// Bielecki & Rutkowski (2002) & Lando (2004) Corporate Bond Rating-Trigger Step-Up
// Coupon Covenant & Downgrade Convexity Hedge Engine.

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
    pub downgrade_loss_hedge_ratio: T,
}

/// Exponential of a two-state transient Markov generator. Row deficits are
/// default intensities; zero/repeated eigenvalues retain their full jets.
pub fn try_markov_transition_2x2<T: Real>(
    a: [[T; 2]; 2],
    dt: T,
) -> Result<[[T; 2]; 2], &'static str> {
    if !dt.all_lanes_finite()
        || dt.val() < 0.0
        || a.iter().flatten().any(|x| !x.all_lanes_finite())
        || a[0][1].val() < 0.0
        || a[1][0].val() < 0.0
        || a.iter().any(|row| row[0].val() + row[1].val() > 0.0)
    {
        return Err("invalid transient two-state generator");
    }
    let m = (a[0][0] + a[1][1]) * 0.5;
    let d = (a[0][0] - a[1][1]) * 0.5;
    let delta = d * d + a[0][1] * a[1][0];
    let z = dt * dt * delta;
    if !z.val().is_finite() {
        return Err("unrepresentable two-state scale");
    }
    let (c, ss) = if z.val().abs() <= 0.25 {
        let mut c = T::one();
        let mut ss = T::one();
        for n in (1..=16).rev() {
            c = T::one() + z * c / ((2 * n - 1) * (2 * n)) as f64;
            ss = T::one() + z * ss / ((2 * n) * (2 * n + 1)) as f64;
        }
        let e = (m * dt).exp();
        (e * c, e * dt * ss)
    } else {
        let d0 = delta.sqrt();
        let ep = ((m + d0) * dt).exp();
        let em = ((m - d0) * dt).exp();
        ((ep + em) * 0.5, dt * ep * expm1_ratio(d0 * dt * -2.0).0)
    };
    let out = [[c + ss * d, ss * a[0][1]], [ss * a[1][0], c - ss * d]];
    if out.iter().flatten().any(|x| !x.all_lanes_finite()) {
        Err("non-finite two-state transition")
    } else {
        Ok(out)
    }
}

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
    let rec = spec
        .recovery_rate_r
        .max_val(T::zero())
        .min_val(T::from_f64(0.95));
    let r = spec.ois_discount_rate_r;
    let t_mat = spec.maturity_years_t.max_val(T::zero());

    // Exact 4-step Markov generator integration across [0, T] starting in IG state (1, 0):
    let dt = t_mat / T::from_f64(4.0);
    let mut p_ig = T::one();
    let mut p_hy = T::zero();
    let mut p_def = T::zero();

    let mut pv_base_coupons = T::zero();
    let mut pv_step_up_coupons = T::zero();
    let mut pv_recovery = T::zero();
    let mut pv_pure_ig_coupons = T::zero();
    let mut p_pure_ig = T::one();

    // Exact 2x2 continuous-time Markov chain matrix exponential P(dt) = exp(Q * dt) via Sylvester's formula:
    let out_ig = l_down + ld_ig;
    let out_hy = l_up + ld_hy;
    let [[p_ig_ig, p_ig_hy], [p_hy_ig, p_hy_hy]] =
        try_markov_transition_2x2([[-out_ig, l_down], [l_up, -out_hy]], dt)
            .expect("invalid two-state rating generator");

    let step_decay_pure = (-ld_ig * dt).exp();
    let c0_100_dt = dt * T::from_f64(100.0) * c0;
    let dc_100_dt = dt * T::from_f64(100.0) * dc;
    let rec_100 = T::from_f64(100.0) * rec;
    let mut df_t = T::zero();
    for step in 1..=4 {
        let tk = dt * T::from_f64(step as f64);
        let df = (-r * tk).exp();
        df_t = df;

        let next_ig = p_ig * p_ig_ig + p_hy * p_hy_ig;
        let next_hy = p_ig * p_ig_hy + p_hy * p_hy_hy;
        let surv = next_ig + next_hy;
        let d_def = ((p_ig + p_hy) - surv).max_val(T::zero());

        p_ig = next_ig;
        p_hy = next_hy;
        p_def += d_def;

        let next_pure_ig = p_pure_ig * step_decay_pure;
        let d_pure_def = p_pure_ig - next_pure_ig;
        p_pure_ig = next_pure_ig;

        pv_base_coupons += df * c0_100_dt * surv;
        pv_step_up_coupons += df * dc_100_dt * p_hy;
        pv_recovery += df * rec_100 * d_def;
        pv_pure_ig_coupons += df * c0_100_dt * p_pure_ig + df * rec_100 * d_pure_def;
    }

    let straight_val = pv_base_coupons + pv_recovery + T::from_f64(100.0) * df_t * (p_ig + p_hy);
    let pure_ig_val = pv_pure_ig_coupons + T::from_f64(100.0) * df_t * p_pure_ig;
    let covenanted_val = straight_val + pv_step_up_coupons;

    let downgrade_drag = (pure_ig_val - straight_val).max_val(T::from_f64(1e-4));
    let hedge_ratio = pv_step_up_coupons / downgrade_drag;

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
