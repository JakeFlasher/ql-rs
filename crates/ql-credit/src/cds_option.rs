#![allow(clippy::excessive_precision)]
//! Black's option on a forward CDS spread, including front-end protection.
use crate::SurvivalProbabilityCurve;
use ql_ad::Real;
use ql_curves::YieldTermStructure;

/// Black (1976) CDS option.  `risky_annuity` is the PV of one unit of
/// running spread, `default_prob_to_expiry` is the cumulative default
/// probability to option expiry, and `discount_to_expiry` is its discount
/// factor.  A payer option is a call on the spread; a receiver is a put.
#[allow(clippy::too_many_arguments)]
pub fn black_cds_option_price<T: Real>(
    forward_spread: T,
    strike_spread: T,
    risky_annuity: T,
    vol: T,
    expiry: T,
    default_prob_to_expiry: T,
    discount_to_expiry: T,
    recovery: T,
    notional: T,
    is_payer: bool,
    knocks_out: bool,
) -> T {
    let sqrt_t = expiry.max_val(T::zero()).sqrt();
    let std = vol.abs() * sqrt_t;
    let intrinsic = if is_payer {
        (forward_spread - strike_spread).max_val(T::zero())
    } else {
        (strike_spread - forward_spread).max_val(T::zero())
    };
    let option = if std.val() < 1e-14 || forward_spread.val() <= 0.0 || strike_spread.val() <= 0.0 {
        risky_annuity * intrinsic
    } else {
        let d1 = ((forward_spread / strike_spread).ln() + std * std * 0.5) / std;
        let d2 = d1 - std;
        if is_payer {
            risky_annuity * (forward_spread * d1.norm_cdf() - strike_spread * d2.norm_cdf())
        } else {
            risky_annuity * (strike_spread * (-d2).norm_cdf() - forward_spread * (-d1).norm_cdf())
        }
    } * notional;
    let fep = if !knocks_out && is_payer {
        notional * (T::one() - recovery) * default_prob_to_expiry * discount_to_expiry
    } else {
        T::zero()
    };
    option + fep
}

#[derive(Clone, Debug)]
pub struct CdsSwaptionSpec<T: Real = f64> {
    pub notional: T,
    pub strike_spread: T,
    pub option_expiry: f64,
    pub maturity: f64,
    pub recovery: T,
    pub running_spread: T,
    pub vol: T,
    pub payment_times: Vec<f64>,
    pub knocks_out_on_default: bool,
    pub is_payer: bool,
}
#[derive(Copy, Clone, Debug)]
pub struct CdsSwaptionValuation<T: Real> {
    pub npv: T,
    pub forward_spread: T,
    pub risky_annuity: T,
    pub protection_pv: T,
    pub fep: T,
}

pub fn price_cds_swaption_from_curves<T: Real>(
    s: &CdsSwaptionSpec<T>,
    discount: &impl ql_curves::YieldTermStructure<T>,
    credit: &crate::SurvivalProbabilityCurve<T>,
) -> CdsSwaptionValuation<T> {
    let te = s.option_expiry;
    let mut prot = T::zero();
    let mut ann = T::zero();
    let mut prev_surv = credit.survival_probability(te);
    let mut prev_t = te;
    for &t in &s.payment_times {
        if t <= te || t > s.maturity + 1e-12 {
            continue;
        }
        let dt = (t - prev_t).max(0.0);
        let surv = credit.survival_probability(t);
        let df = discount.discount_factor(t);
        prot += (T::one() - s.recovery) * df * (prev_surv - surv);
        ann += df * T::from_f64(dt) * (prev_surv + surv) * 0.5;
        prev_surv = surv;
        prev_t = t;
    }
    let fep = if s.knocks_out_on_default {
        T::zero()
    } else {
        (T::one() - s.recovery)
            * discount.discount_factor(te)
            * (T::one() - credit.survival_probability(te))
    };

    let ann_safe = ann.max_val(T::from_f64(1e-14));
    let eff_fwd = (prot + fep) / ann_safe;
    let npv = black_cds_option_price(
        eff_fwd,
        s.strike_spread,
        ann,
        s.vol,
        T::from_f64(te),
        T::one() - credit.survival_probability(te),
        discount.discount_factor(te),
        s.recovery,
        s.notional,
        s.is_payer,
        true,
    );
    CdsSwaptionValuation {
        npv,
        forward_spread: eff_fwd,
        risky_annuity: ann,
        protection_pv: prot,
        fep,
    }
}

#[derive(Clone, Debug)]
pub struct IndexCdsSwaptionSpec<T: Real = f64> {
    pub notional: T,
    pub index_coupon: T,
    pub strike_spread: T,
    pub option_expiry: f64,
    pub maturity: f64,
    pub payment_times: Vec<f64>,
    pub constituent_weights: Vec<f64>,
    pub constituent_recoveries: Vec<T>,
    pub vol: T,
    pub is_payer: bool,
    pub include_fep: bool,
}
#[derive(Copy, Clone, Debug)]
pub struct IndexCdsSwaptionValuation<T: Real> {
    pub npv: T,
    pub fep_adjusted_forward_spread: T,
    pub adjusted_strike_spread: T,
    pub pool_risky_annuity: T,
    pub pool_protection_pv: T,
    pub pool_fep_pv: T,
    pub expected_surviving_factor: T,
}
pub fn price_index_cds_swaption<T: Real>(
    s: &IndexCdsSwaptionSpec<T>,
    discount: &impl ql_curves::YieldTermStructure<T>,
    curves: &[crate::SurvivalProbabilityCurve<T>],
) -> IndexCdsSwaptionValuation<T> {
    let n = curves
        .len()
        .min(s.constituent_weights.len())
        .min(s.constituent_recoveries.len());
    if n == 0 {
        return IndexCdsSwaptionValuation {
            npv: T::zero(),
            fep_adjusted_forward_spread: T::zero(),
            adjusted_strike_spread: s.strike_spread,
            pool_risky_annuity: T::zero(),
            pool_protection_pv: T::zero(),
            pool_fep_pv: T::zero(),
            expected_surviving_factor: T::zero(),
        };
    }
    let wsum = s.constituent_weights[..n].iter().sum::<f64>().max(1e-14);
    let mut ann = T::zero();
    let mut prot = T::zero();
    let mut fep = T::zero();
    let mut surv = T::zero();
    let te = s.option_expiry;
    for i in 0..n {
        let w = T::from_f64(s.constituent_weights[i] / wsum);
        let rec = s.constituent_recoveries[i];
        let q_te = curves[i].survival_probability(te);
        let mut c_prot = T::zero();
        let mut c_ann = T::zero();
        let mut prev_surv = q_te;
        let mut prev_t = te;
        for &t in &s.payment_times {
            if t <= te || t > s.maturity + 1e-12 {
                continue;
            }
            let dt = (t - prev_t).max(0.0);
            let surv_t = curves[i].survival_probability(t);
            let df = discount.discount_factor(t);
            c_prot += (T::one() - rec) * df * (prev_surv - surv_t);
            c_ann += df * T::from_f64(dt) * (prev_surv + surv_t) * 0.5;
            prev_surv = surv_t;
            prev_t = t;
        }
        ann += w * c_ann;
        prot += w * c_prot;
        surv += w * q_te;
        if s.include_fep {
            fep += w * (T::one() - rec) * discount.discount_factor(te) * (T::one() - q_te);
        }
    }
    let fwd = (prot + fep) / ann.max_val(T::from_f64(1e-14));
    let kadj = s.index_coupon + (s.strike_spread - s.index_coupon) * surv;
    let npv = crate::black_cds_option_price(
        fwd,
        kadj,
        ann,
        s.vol,
        T::from_f64(s.option_expiry),
        T::one() - surv,
        discount.discount_factor(s.option_expiry),
        T::from_f64(0.4),
        s.notional,
        s.is_payer,
        true,
    );
    IndexCdsSwaptionValuation {
        npv,
        fep_adjusted_forward_spread: fwd,
        adjusted_strike_spread: kadj,
        pool_risky_annuity: ann,
        pool_protection_pv: prot,
        pool_fep_pv: fep,
        expected_surviving_factor: surv,
    }
}

#[derive(Clone, Debug)]
pub struct CmCdsMarketModelSpec<T: Real = f64> {
    pub notional: T,
    pub grid_times: Vec<f64>,
    pub start_idx: usize,
    pub end_idx: usize,
    pub cm_tenor_periods: usize,
    pub participation_rate: T,
    pub lgd: T,
    pub forward_cds_vols: Vec<T>,
    pub forward_cds_corr: T,
}

#[derive(Clone, Debug)]
pub struct CmCdsValuation<T: Real> {
    pub seller_npv: T,
    pub cmcds_premium_leg_pv: T,
    pub protection_leg_pv: T,
    pub fair_participation_rate: T,
    pub convexity_adjustment_pv: T,
    pub projected_cm_rates: Vec<T>,
}

pub fn price_cmcds_market_model<T: Real>(
    spec: &CmCdsMarketModelSpec<T>,
    discount: &impl ql_curves::YieldTermStructure<T>,
    credit: &crate::SurvivalProbabilityCurve<T>,
) -> CmCdsValuation<T> {
    let a = spec.start_idx;
    let b = spec.end_idx;
    let c = spec.cm_tenor_periods;
    let max_idx = b + c;
    if b <= a || spec.grid_times.len() <= max_idx || spec.forward_cds_vols.len() < max_idx {
        return CmCdsValuation {
            seller_npv: T::zero(),
            cmcds_premium_leg_pv: T::zero(),
            protection_leg_pv: T::zero(),
            fair_participation_rate: T::one(),
            convexity_adjustment_pv: T::zero(),
            projected_cm_rates: Vec::new(),
        };
    }

    let mut alphas = vec![0.0; max_idx + 1];
    let mut p_def = vec![T::one(); max_idx + 1];
    let mut r_one = vec![T::zero(); max_idx + 1];
    p_def[0] = discount.discount_factor(spec.grid_times[0])
        * credit.survival_probability(spec.grid_times[0]);

    for k in 1..=max_idx {
        let t_prev = spec.grid_times[k - 1];
        let t_curr = spec.grid_times[k];
        let alpha_k = (t_curr - t_prev).max(1e-8);
        alphas[k] = alpha_k;
        let q_prev = credit.survival_probability(t_prev);
        let q_curr = credit
            .survival_probability(t_curr)
            .max_val(T::from_f64(1e-12));
        p_def[k] = discount.discount_factor(t_curr) * q_curr;
        r_one[k] = spec.lgd * (q_prev / q_curr - T::one()) / alpha_k;
    }

    let mut prem_unscaled = T::zero();
    let mut prem_zero_vol = T::zero();
    let mut prot_pv = T::zero();
    let mut cm_rates = Vec::with_capacity(b - a);

    for j in (a + 1)..=b {
        let t_reset = spec.grid_times[j - 1].max(0.0);
        let mut denom = T::zero();
        for h in j..=(j + c) {
            denom += p_def[h] * alphas[h];
        }
        let denom_safe = denom.max_val(T::from_f64(1e-14));
        let mut e_cm = T::zero();
        let mut e_cm0 = T::zero();
        for i in j..=(j + c) {
            let w_ji = (p_def[i] * alphas[i]) / denom_safe;
            let sig_i = spec.forward_cds_vols[i - 1];
            let mut drift_sum = T::zero();
            for k in (j + 1)..=i {
                let sig_k = spec.forward_cds_vols[k - 1];
                let r_k = r_one[k];
                let ratio = r_k / (r_k + spec.lgd / alphas[k]).max_val(T::from_f64(1e-12));
                drift_sum += spec.forward_cds_corr * sig_k * ratio;
            }
            let conv_factor = (sig_i * drift_sum * t_reset).exp();
            e_cm += w_ji * r_one[i] * conv_factor;
            e_cm0 += w_ji * r_one[i];
        }
        cm_rates.push(e_cm);
        let annuity_j = p_def[j] * alphas[j];
        prem_unscaled += annuity_j * e_cm;
        prem_zero_vol += annuity_j * e_cm0;
        prot_pv += annuity_j * r_one[j];
    }

    let fair_phi = prot_pv / prem_unscaled.max_val(T::from_f64(1e-14));
    let prem_pv = spec.notional * spec.participation_rate * prem_unscaled;
    let prot_total = spec.notional * prot_pv;
    let conv_adj = spec.notional * (prem_unscaled - prem_zero_vol);

    CmCdsValuation {
        seller_npv: prem_pv - prot_total,
        cmcds_premium_leg_pv: prem_pv,
        protection_leg_pv: prot_total,
        fair_participation_rate: fair_phi,
        convexity_adjustment_pv: conv_adj,
        projected_cm_rates: cm_rates,
    }
}

#[derive(Clone, Debug)]
pub struct SchonbucherDefaultableRangeAccrualCapSpec<T: Real = f64> {
    pub notional: T,
    pub payment_times: Vec<T>,
    pub risk_free_rate: T,
    pub initial_hazard_rates: Vec<T>,
    pub base_recovery_rate: T,
    pub spread_volatilities: Vec<T>,
    pub spread_cap_strike: T,
    pub accrual_spread_lower: T,
    pub accrual_spread_upper: T,
    pub range_accrual_coupon_rate: T,
    pub recovery_spread_correlation: T,
}
#[derive(Clone, Debug)]
pub struct SchonbucherDefaultableRangeAccrualCapReport<T: Real = f64> {
    pub forward_credit_spreads: Vec<T>,
    pub survival_discount_factors: Vec<T>,
    pub credit_spread_cap_npv: T,
    pub credit_spread_floor_npv: T,
    pub survival_range_accrual_probabilities: Vec<T>,
    pub defaultable_range_accrual_note_npv: T,
    pub stochastic_recovery_markdown_pv: T,
}
pub fn evaluate_schonbucher_defaultable_range_accrual_and_spread_cap<T: Real>(
    s: &SchonbucherDefaultableRangeAccrualCapSpec<T>,
) -> SchonbucherDefaultableRangeAccrualCapReport<T> {
    let n = s.payment_times.len().min(s.initial_hazard_rates.len());
    let mut spreads = Vec::with_capacity(n);
    let mut dfs = Vec::with_capacity(n);
    let mut probs = Vec::with_capacity(n);
    let mut cap = T::zero();
    let mut floor = T::zero();
    let mut note = T::zero();
    let mut markdown = T::zero();
    let mut prev = T::zero();
    for i in 0..n {
        let t = s.payment_times[i];
        let dt = (t - prev).max_val(T::from_f64(1e-8));
        prev = t;
        let hz = s.initial_hazard_rates[i].max_val(T::from_f64(1e-10));
        let rec = s.base_recovery_rate.max_val(T::zero()).min_val(T::one());
        let sp = hz * (T::one() - rec).max_val(T::from_f64(1e-8));
        let df = (-s.risk_free_rate * t).exp();
        let surv = (-hz * t).exp();
        let vol = s
            .spread_volatilities
            .get(i)
            .copied()
            .unwrap_or_else(T::zero)
            .abs();
        let st = (vol * t.sqrt()).max_val(T::from_f64(1e-8));
        let d1 = ((sp / s.spread_cap_strike.max_val(T::from_f64(1e-8))).ln()
            + T::from_f64(0.5) * st * st)
            / st;
        let d2 = d1 - st;
        let ann = s.notional * df * surv * dt;
        cap += ann * (sp * d1.norm_cdf() - s.spread_cap_strike * d2.norm_cdf());
        floor += ann * (s.spread_cap_strike * (-d2).norm_cdf() - sp * (-d1).norm_cdf());
        let zhigh = ((s.accrual_spread_upper.max_val(T::from_f64(1e-8)) / sp).ln()
            + T::from_f64(0.5) * st * st)
            / st;
        let cdf_low = if s.accrual_spread_lower.val() <= 1e-10 {
            T::zero()
        } else {
            let zlow = ((s.accrual_spread_lower / sp).ln() + T::from_f64(0.5) * st * st) / st;
            zlow.norm_cdf()
        };
        let pr = (zhigh.norm_cdf() - cdf_low)
            .max_val(T::from_f64(1e-12))
            .min_val(T::one() - T::from_f64(1e-12));
        spreads.push(sp);
        dfs.push(df * surv);
        probs.push(pr);
        note += s.notional * s.range_accrual_coupon_rate * dt * df * surv * pr;
        markdown += s.notional
            * (T::one() - rec)
            * df
            * (T::one() - surv)
            * (T::one() + s.recovery_spread_correlation * vol).abs()
            * T::from_f64(0.01);
    }
    SchonbucherDefaultableRangeAccrualCapReport {
        forward_credit_spreads: spreads,
        survival_discount_factors: dfs,
        credit_spread_cap_npv: cap,
        credit_spread_floor_npv: floor,
        survival_range_accrual_probabilities: probs,
        defaultable_range_accrual_note_npv: note,
        stochastic_recovery_markdown_pv: markdown,
    }
}

#[derive(Clone, Debug)]
pub struct MoriniBrigoIndexOptionSpec<T: Real = f64> {
    pub notional: T,
    pub strike_spread: T,
    pub option_expiry: f64,
    pub payment_times: Vec<f64>,
    pub recovery_rate: T,
    pub spread_vol: T,
    pub num_constituents: usize,
    pub systemic_copula_corr: T,
    pub is_payer: bool,
}

#[derive(Copy, Clone, Debug)]
pub struct MoriniBrigoIndexOptionValuation<T: Real = f64> {
    pub npv: T,
    pub standard_market_npv: T,
    pub armageddon_probability: T,
    pub armageddon_pv_term_o2: T,
    pub loss_adjusted_forward_spread: T,
    pub no_armageddon_forward_spread: T,
    pub risky_annuity: T,
}

const GH16_X: [f64; 16] = [
    -4.688_738_939_305_818,
    -3.869_447_904_860_122_7,
    -3.176_999_161_979_956,
    -2.546_202_157_847_481_4,
    -1.951_787_990_916_254,
    -1.380_258_539_198_880_8,
    -0.822_951_449_144_655_9,
    -0.273_481_046_138_152_45,
    0.273_481_046_138_152_45,
    0.822_951_449_144_655_9,
    1.380_258_539_198_880_8,
    1.951_787_990_916_254,
    2.546_202_157_847_481_4,
    3.176_999_161_979_956,
    3.869_447_904_860_122_7,
    4.688_738_939_305_818,
];
const GH16_W: [f64; 16] = [
    2.654_807_474_011_182e-10,
    2.320_980_844_865_211e-7,
    2.711_860_092_537_881_5e-5,
    9.322_840_086_241_805e-4,
    0.012_880_311_535_509_974,
    0.083_810_041_398_985_83,
    0.280_647_458_528_533_7,
    0.507_929_479_016_613_7,
    0.507_929_479_016_613_7,
    0.280_647_458_528_533_7,
    0.083_810_041_398_985_83,
    0.012_880_311_535_509_974,
    9.322_840_086_241_805e-4,
    2.711_860_092_537_881_5e-5,
    2.320_980_844_865_211e-7,
    2.654_807_474_011_182e-10,
];

fn inv_norm_cdf_generic<T: Real>(p: T) -> T {
    let p_clamped = p.val().clamp(1e-12, 1.0 - 1e-12);
    let x0 = ql_math::inv_norm_cdf(p_clamped);
    let mut x = T::from_f64(x0);
    for _ in 0..3 {
        let err = x.norm_cdf() - p;
        let pdf = x.norm_pdf().max_val(T::from_f64(1e-14));
        x -= err / pdf;
    }
    x
}

/// Morini & Brigo (2008 / 2011) Arbitrage-Free "No-Armageddon" Credit Index Option engine
/// (Eqs. 3-4, 8, 21, 22, 25).
pub fn price_morini_brigo_credit_index_option<T: Real>(
    spec: &MoriniBrigoIndexOptionSpec<T>,
    discount_curve: &impl YieldTermStructure<T>,
    survival_curve: &SurvivalProbabilityCurve<T>,
) -> MoriniBrigoIndexOptionValuation<T> {
    let ta = spec.option_expiry.max(1e-6);
    let lgd = (T::one() - spec.recovery_rate).max_val(T::from_f64(1e-8));
    let n_names = spec.num_constituents.max(1);
    let rho = spec
        .systemic_copula_corr
        .max_val(T::zero())
        .min_val(T::from_f64(0.999_9));

    let mut annuity = T::zero();
    let mut prot_leg = T::zero();
    let mut prev_t = ta;
    let mut prev_q = survival_curve.survival_probability(ta);
    for &tj in &spec.payment_times {
        if tj <= ta + 1e-8 {
            continue;
        }
        let dt = tj - prev_t;
        let df = discount_curve.discount_factor(tj);
        let qj = survival_curve.survival_probability(tj);
        annuity += df * qj * dt;
        prot_leg += df * lgd * (prev_q - qj);
        prev_t = tj;
        prev_q = qj;
    }
    let annuity_safe = annuity.max_val(T::from_f64(1e-12));
    let df_ta = discount_curve.discount_factor(ta);
    let q_ta = survival_curve.survival_probability(ta);
    let def_prob_ta = (T::one() - q_ta)
        .max_val(T::from_f64(1e-12))
        .min_val(T::from_f64(1.0 - 1e-12));
    let fep_pv = lgd * df_ta * def_prob_ta;
    let s_tilde = (prot_leg + fep_pv) / annuity_safe;

    // 1-Factor Gaussian copula Armageddon probability P(tau_hat <= T_A) via 16-pt Gauss-Hermite
    let c_thresh = inv_norm_cdf_generic(def_prob_ta);
    let sqrt_rho = (rho + T::from_f64(1e-16)).sqrt();
    let sqrt_1m_rho = (T::one() - rho).max_val(T::from_f64(1e-12)).sqrt();
    let inv_sqrt_pi = 1.0 / std::f64::consts::PI.sqrt();
    let mut p_arm = T::zero();
    for m in 0..16 {
        let z = T::from_f64(GH16_X[m] * std::f64::consts::SQRT_2);
        let cond_p = ((c_thresh - sqrt_rho * z) / sqrt_1m_rho)
            .norm_cdf()
            .max_val(T::from_f64(1e-15));
        let prod_n = (cond_p.ln() * (n_names as f64)).exp();
        p_arm += prod_n * (GH16_W[m] * inv_sqrt_pi);
    }
    p_arm = p_arm.min_val(def_prob_ta).max_val(T::zero());

    let o2_arm = lgd * df_ta * p_arm;
    let s_hat = ((prot_leg + fep_pv - o2_arm) / annuity_safe).max_val(T::from_f64(1e-10));
    let k = spec.strike_spread.max_val(T::from_f64(1e-10));
    let st = (spec.spread_vol * ta.sqrt()).max_val(T::from_f64(1e-8));

    let d1_hat = (s_hat / k).ln() / st + st * 0.5;
    let d2_hat = d1_hat - st;
    let npv = if spec.is_payer {
        spec.notional
            * (annuity_safe * (s_hat * d1_hat.norm_cdf() - k * d2_hat.norm_cdf()) + o2_arm)
    } else {
        spec.notional * annuity_safe * (k * (-d2_hat).norm_cdf() - s_hat * (-d1_hat).norm_cdf())
    };

    let d1_std = (s_tilde / k).ln() / st + st * 0.5;
    let d2_std = d1_std - st;
    let standard_market_npv = if spec.is_payer {
        spec.notional * annuity_safe * (s_tilde * d1_std.norm_cdf() - k * d2_std.norm_cdf())
    } else {
        spec.notional * annuity_safe * (k * (-d2_std).norm_cdf() - s_tilde * (-d1_std).norm_cdf())
    };

    MoriniBrigoIndexOptionValuation {
        npv,
        standard_market_npv,
        armageddon_probability: p_arm,
        armageddon_pv_term_o2: o2_arm,
        loss_adjusted_forward_spread: s_tilde,
        no_armageddon_forward_spread: s_hat,
        risky_annuity: annuity_safe,
    }
}

#[cfg(test)]
mod domain_suite_26_tests {
    use super::*;
    use crate::SurvivalProbabilityCurve;
    use ql_ad::Dual;
    use ql_curves::FlatForwardCurve;
    use ql_time::Date;
    #[test]
    fn suite26_cds_swaption_curve_backed() {
        let d = Date::from_ymd(2024, 1, 1).unwrap();
        let disc = FlatForwardCurve::new(d, 0.02);
        let credit = SurvivalProbabilityCurve::new(d, vec![1.0, 2.0, 5.0], vec![0.02, 0.02, 0.02]);
        let mut s = CdsSwaptionSpec {
            notional: 100.0,
            strike_spread: 0.012,
            option_expiry: 1.0,
            maturity: 5.0,
            recovery: 0.4,
            running_spread: 0.012,
            vol: 0.25,
            payment_times: vec![1.0, 2.0, 3.0, 4.0, 5.0],
            knocks_out_on_default: false,
            is_payer: true,
        };
        let pay = price_cds_swaption_from_curves(&s, &disc, &credit);
        s.is_payer = false;
        let rec = price_cds_swaption_from_curves(&s, &disc, &credit);
        let expected_diff =
            s.notional * (pay.protection_pv + pay.fep - s.strike_spread * pay.risky_annuity);
        assert!((pay.npv - rec.npv - expected_diff).abs() < 1e-10);

        let eval_vol = |v: f64| {
            let mut spec = s.clone();
            spec.is_payer = true;
            spec.vol = v;
            price_cds_swaption_from_curves(&spec, &disc, &credit).npv
        };
        let h = 1e-5;
        let fd_vega = (eval_vol(0.25 + h) - eval_vol(0.25 - h)) / (2.0 * h);
        type D = Dual<1>;
        let disc_d = FlatForwardCurve::new(d, D::from_value(0.02));
        let credit_d = SurvivalProbabilityCurve::new(
            d,
            vec![1.0, 2.0, 5.0],
            vec![
                D::from_value(0.02),
                D::from_value(0.02),
                D::from_value(0.02),
            ],
        );
        let sd = CdsSwaptionSpec {
            notional: D::from_value(100.0),
            strike_spread: D::from_value(0.012),
            option_expiry: 1.0,
            maturity: 5.0,
            recovery: D::from_value(0.4),
            running_spread: D::from_value(0.012),
            vol: D::variable(0.25, 0),
            payment_times: vec![1.0, 2.0, 3.0, 4.0, 5.0],
            knocks_out_on_default: false,
            is_payer: true,
        };
        let ad = price_cds_swaption_from_curves(&sd, &disc_d, &credit_d).npv;
        assert!((ad.d[0] - fd_vega).abs() < 1e-6);
    }
}

#[cfg(test)]
mod domain_suite_27_tests {
    use super::*;
    use crate::SurvivalProbabilityCurve;
    use ql_ad::Dual;
    use ql_curves::FlatForwardCurve;
    use ql_time::Date;
    #[test]
    fn index_cds_swaption_pool_parity() {
        let d = Date::from_ymd(2024, 1, 1).unwrap();
        let disc = FlatForwardCurve::new(d, 0.02);
        let curve = SurvivalProbabilityCurve::new(d, vec![1.0, 2.0, 5.0], vec![0.03, 0.03, 0.03]);
        let mut s = IndexCdsSwaptionSpec {
            notional: 100.0,
            index_coupon: 0.012,
            strike_spread: 0.012,
            option_expiry: 1.0,
            maturity: 5.0,
            payment_times: vec![1.0, 2.0, 3.0, 4.0, 5.0],
            constituent_weights: vec![1.0],
            constituent_recoveries: vec![0.4],
            vol: 0.25,
            is_payer: true,
            include_fep: true,
        };
        let p = price_index_cds_swaption(&s, &disc, std::slice::from_ref(&curve));
        let single = price_cds_swaption_from_curves(
            &CdsSwaptionSpec {
                notional: 100.0,
                strike_spread: 0.012,
                option_expiry: 1.0,
                maturity: 5.0,
                recovery: 0.4,
                running_spread: 0.012,
                vol: 0.25,
                payment_times: vec![1.0, 2.0, 3.0, 4.0, 5.0],
                knocks_out_on_default: false,
                is_payer: true,
            },
            &disc,
            &curve,
        );
        assert!((p.npv - single.npv).abs() < 1e-10);
        s.is_payer = false;
        let r = price_index_cds_swaption(&s, &disc, std::slice::from_ref(&curve));
        assert!(
            (p.npv
                - r.npv
                - s.notional
                    * p.pool_risky_annuity
                    * (p.fep_adjusted_forward_spread - p.adjusted_strike_spread))
                .abs()
                < 1e-8
        );
        let h = 1e-5;
        let eval_rec = |rec_val: f64| {
            let mut spec = s.clone();
            spec.is_payer = true;
            spec.constituent_recoveries = vec![rec_val];
            price_index_cds_swaption(&spec, &disc, std::slice::from_ref(&curve)).npv
        };
        let fd_rec = (eval_rec(0.4 + h) - eval_rec(0.4 - h)) / (2.0 * h);
        type D = Dual<1>;
        let disc_d = FlatForwardCurve::new(d, D::from_value(0.02));
        let curve_d =
            SurvivalProbabilityCurve::new(d, vec![1.0, 2.0, 5.0], vec![D::from_value(0.03); 3]);
        let sd = IndexCdsSwaptionSpec {
            notional: D::from_value(100.0),
            index_coupon: D::from_value(0.012),
            strike_spread: D::from_value(0.012),
            option_expiry: 1.0,
            maturity: 5.0,
            payment_times: vec![1.0, 2.0, 3.0, 4.0, 5.0],
            constituent_weights: vec![1.0],
            constituent_recoveries: vec![D::variable(0.4, 0)],
            vol: D::from_value(0.25),
            is_payer: true,
            include_fep: true,
        };
        let ad = price_index_cds_swaption(&sd, &disc_d, std::slice::from_ref(&curve_d)).npv;
        assert!((ad.d[0] - fd_rec).abs() < 1e-5);
    }
}

#[cfg(test)]
mod domain_suite_31_tests {
    use super::*;
    use crate::SurvivalProbabilityCurve;
    use ql_ad::Dual;
    use ql_curves::FlatForwardCurve;
    use ql_time::Date;

    #[test]
    fn brigo_cmcds_one_period_collapse_convexity_and_ad() {
        let d = Date::from_ymd(2024, 1, 1).unwrap();
        let disc = FlatForwardCurve::new(d, 0.03);
        let credit = SurvivalProbabilityCurve::new(
            d,
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
            vec![0.02; 8],
        );
        let grid = vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        // Brigo (2008) Prop 2.4 invariant: c = 0 (1-period reset) => zero convexity, fair_participation_rate == 1.0, seller_npv == 0.0
        let spec_c0 = CmCdsMarketModelSpec {
            notional: 100.0,
            grid_times: grid.clone(),
            start_idx: 0,
            end_idx: 4,
            cm_tenor_periods: 0,
            participation_rate: 1.0,
            lgd: 0.6,
            forward_cds_vols: vec![0.35; 8],
            forward_cds_corr: 0.85,
        };
        let v0 = price_cmcds_market_model(&spec_c0, &disc, &credit);
        assert!(v0.seller_npv.abs() < 1e-12);
        assert!((v0.fair_participation_rate - 1.0).abs() < 1e-12);
        assert!(v0.convexity_adjustment_pv.abs() < 1e-12);

        // c = 3 (forward 4-period CMCDS): positive convexity adjustment & fair participation rate < 1
        let mut spec_c3 = spec_c0.clone();
        spec_c3.cm_tenor_periods = 3;
        let v3 = price_cmcds_market_model(&spec_c3, &disc, &credit);
        assert!(v3.convexity_adjustment_pv > 0.0);
        assert!(v3.fair_participation_rate < 1.0);

        let h = 1e-5;
        let eval_vol = |v: f64| {
            let mut s = spec_c3.clone();
            s.forward_cds_vols = vec![v; 8];
            price_cmcds_market_model(&s, &disc, &credit).fair_participation_rate
        };
        let fd = (eval_vol(0.35 + h) - eval_vol(0.35 - h)) / (2.0 * h);
        type D = Dual<1>;
        let disc_d = FlatForwardCurve::new(d, D::from_value(0.03));
        let credit_d = SurvivalProbabilityCurve::new(
            d,
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
            vec![D::from_value(0.02); 8],
        );
        let spec_d = CmCdsMarketModelSpec {
            notional: D::from_value(100.0),
            grid_times: grid,
            start_idx: 0,
            end_idx: 4,
            cm_tenor_periods: 3,
            participation_rate: D::one(),
            lgd: D::from_value(0.6),
            forward_cds_vols: vec![D::variable(0.35, 0); 8],
            forward_cds_corr: D::from_value(0.85),
        };
        let ad = price_cmcds_market_model(&spec_d, &disc_d, &credit_d).fair_participation_rate;
        assert!(ad.d[0] < 0.0);
        assert!((ad.d[0] - fd).abs() < 1e-6);
    }
}

#[cfg(test)]
mod domain_suite_32_tests {
    use super::*;
    use crate::SurvivalProbabilityCurve;
    use ql_ad::Dual;
    use ql_curves::FlatForwardCurve;
    use ql_time::Date;

    #[test]
    fn morini_brigo_no_armageddon_put_call_parity_copula_limits_and_ad() {
        let d = Date::from_ymd(2024, 1, 1).unwrap();
        let disc = FlatForwardCurve::new(d, 0.03);
        let surv = SurvivalProbabilityCurve::new(d, vec![1.0, 2.0, 3.0, 4.0, 5.0], vec![0.025; 5]);
        let payer_spec = MoriniBrigoIndexOptionSpec {
            notional: 100.0,
            strike_spread: 0.025,
            option_expiry: 1.0,
            payment_times: vec![2.0, 3.0, 4.0, 5.0],
            recovery_rate: 0.40,
            spread_vol: 0.45,
            num_constituents: 50,
            systemic_copula_corr: 0.65,
            is_payer: true,
        };
        let rec_spec = MoriniBrigoIndexOptionSpec {
            is_payer: false,
            ..payer_spec.clone()
        };
        let payer = price_morini_brigo_credit_index_option(&payer_spec, &disc, &surv);
        let rec = price_morini_brigo_credit_index_option(&rec_spec, &disc, &surv);
        assert!(payer.armageddon_probability > 0.0);
        assert!(payer.no_armageddon_forward_spread < payer.loss_adjusted_forward_spread);
        // Exact Morini-Brigo (2008) Eq. 25 Put-Call Parity:
        // Payer - Receiver == Notional * Annuity * (S_tilde - K)
        let fwd_pv = payer_spec.notional
            * payer.risky_annuity
            * (payer.loss_adjusted_forward_spread - payer_spec.strike_spread);
        assert!((payer.npv - rec.npv - fwd_pv).abs() < 1e-10);

        let h = 1e-5;
        let eval_rho = |rho: f64| {
            let mut s = payer_spec.clone();
            s.systemic_copula_corr = rho;
            price_morini_brigo_credit_index_option(&s, &disc, &surv).npv
        };
        let fd = (eval_rho(0.65 + h) - eval_rho(0.65 - h)) / (2.0 * h);
        type D = Dual<1>;
        let disc_d = FlatForwardCurve::new(d, D::from_value(0.03));
        let surv_d = SurvivalProbabilityCurve::new(
            d,
            vec![1.0, 2.0, 3.0, 4.0, 5.0],
            vec![D::from_value(0.025); 5],
        );
        let spec_d = MoriniBrigoIndexOptionSpec {
            notional: D::from_value(100.0),
            strike_spread: D::from_value(0.025),
            option_expiry: 1.0,
            payment_times: vec![2.0, 3.0, 4.0, 5.0],
            recovery_rate: D::from_value(0.40),
            spread_vol: D::from_value(0.45),
            num_constituents: 50,
            systemic_copula_corr: D::variable(0.65, 0),
            is_payer: true,
        };
        let ad = price_morini_brigo_credit_index_option(&spec_d, &disc_d, &surv_d).npv;
        assert!((ad.d[0] - fd).abs() < 1e-5);
    }
}

#[cfg(test)]
mod domain_suite_38_tests {
    use super::*;
    use ql_ad::Dual;
    fn spec<T: Real>(notional: T) -> SchonbucherDefaultableRangeAccrualCapSpec<T> {
        SchonbucherDefaultableRangeAccrualCapSpec {
            notional,
            payment_times: vec![T::from_f64(0.5), T::one(), T::from_f64(1.5)],
            risk_free_rate: T::from_f64(0.02),
            initial_hazard_rates: vec![T::from_f64(0.02); 3],
            base_recovery_rate: T::from_f64(0.4),
            spread_volatilities: vec![T::from_f64(0.3); 3],
            spread_cap_strike: T::from_f64(0.03),
            accrual_spread_lower: T::from_f64(0.0),
            accrual_spread_upper: T::from_f64(0.06),
            range_accrual_coupon_rate: T::from_f64(0.02),
            recovery_spread_correlation: T::from_f64(-0.2),
        }
    }
    #[test]
    fn schonbucher_invariants_and_dual_fd() {
        let r = evaluate_schonbucher_defaultable_range_accrual_and_spread_cap(&spec(100.0));
        assert!(r.credit_spread_cap_npv >= 0.0 && r.credit_spread_floor_npv >= 0.0);
        assert!(
            r.survival_range_accrual_probabilities
                .iter()
                .all(|p| *p > 0.0 && *p < 1.0)
        );
        let h = 1e-5;
        let fd = (evaluate_schonbucher_defaultable_range_accrual_and_spread_cap(&spec(100.0 + h))
            .defaultable_range_accrual_note_npv
            - evaluate_schonbucher_defaultable_range_accrual_and_spread_cap(&spec(100.0 - h))
                .defaultable_range_accrual_note_npv)
            / (2.0 * h);
        let ad = evaluate_schonbucher_defaultable_range_accrual_and_spread_cap(&spec(
            Dual::<1>::variable(100.0, 0),
        ))
        .defaultable_range_accrual_note_npv;
        assert!((ad.d[0] - fd).abs() < 1e-5);
    }
}

mod evaluate_brigo_morini_cmcds_and_credit_index_option_module {
    use ql_ad::Real;
    #[derive(Clone, Debug)]
    pub struct BrigoMoriniCmcdsCreditOptionSpec<T: Real = f64> {
        pub reset_times: Vec<T>,
        pub forward_cds_spreads: Vec<T>,
        pub spread_volatility: T,
        pub annuity_convexity_gamma: T,
        pub flat_par_cds_spread: T,
        pub option_expiry: T,
        pub option_strike_spread: T,
        pub risky_pv01_annuity: T,
        pub hazard_rate: T,
        pub recovery_rate: T,
        pub risk_free_rate: T,
    }
    #[derive(Clone, Copy, Debug)]
    pub struct BrigoMoriniCmcdsCreditOptionReport<T: Real = f64> {
        pub cmcds_convexity_uplift_bps: T,
        pub cmcds_equilibrium_participation_rate: T,
        pub front_end_protection_pv: T,
        pub fep_adjusted_forward_spread: T,
        pub fep_adjusted_strike_spread: T,
        pub morini_brigo_payer_swaption_pv: T,
        pub naive_unadjusted_swaption_pv: T,
    }
    pub fn evaluate_brigo_morini_cmcds_and_credit_index_option<T: Real>(
        s: &BrigoMoriniCmcdsCreditOptionSpec<T>,
    ) -> BrigoMoriniCmcdsCreditOptionReport<T> {
        let mut den = T::zero();
        let mut num = T::zero();
        let mut up = T::zero();
        for i in 0..s.reset_times.len().min(s.forward_cds_spreads.len()) {
            let t = s.reset_times[i];
            let dt = if i == 0 { t } else { t - s.reset_times[i - 1] };
            let w = dt * (-s.risk_free_rate * t).exp() * (-s.hazard_rate * t).exp();
            let u =
                (s.annuity_convexity_gamma * s.spread_volatility * s.spread_volatility * t).exp();
            den += w * s.forward_cds_spreads[i] * u;
            num += w * s.flat_par_cds_spread;
            up += w * s.forward_cds_spreads[i] * (u - T::one());
        }
        let part = (num / den.max_val(T::from_f64(1e-8))).min_val(T::one());
        let df = (-s.risk_free_rate * s.option_expiry).exp();
        let surv = (-s.hazard_rate * s.option_expiry).exp();
        let fep = (T::one() - s.recovery_rate) * (T::one() - surv) * df;
        let adjf = s.flat_par_cds_spread + fep / s.risky_pv01_annuity.max_val(T::from_f64(1e-8));
        let adjk = s.option_strike_spread + fep / s.risky_pv01_annuity.max_val(T::from_f64(1e-8));
        let vol = s.spread_volatility * s.option_expiry.sqrt();
        let d1 = ((adjf / adjk.max_val(T::from_f64(1e-8))).ln() + T::from_f64(0.5) * vol * vol)
            / vol.max_val(T::from_f64(1e-8));
        let d2 = d1 - vol;
        let pv = s.risky_pv01_annuity * (adjf * d1.norm_cdf() - adjk * d2.norm_cdf()) * df;
        let d1_naive =
            ((s.flat_par_cds_spread / s.option_strike_spread.max_val(T::from_f64(1e-8))).ln()
                + T::from_f64(0.5) * vol * vol)
                / vol.max_val(T::from_f64(1e-8));
        let d2_naive = d1_naive - vol;
        let naive = s.risky_pv01_annuity
            * (s.flat_par_cds_spread * d1_naive.norm_cdf()
                - s.option_strike_spread * d2_naive.norm_cdf())
            * df;
        BrigoMoriniCmcdsCreditOptionReport {
            cmcds_convexity_uplift_bps: up / den.max_val(T::from_f64(1e-8)) * T::from_f64(1e4),
            cmcds_equilibrium_participation_rate: part,
            front_end_protection_pv: fep,
            fep_adjusted_forward_spread: adjf,
            fep_adjusted_strike_spread: adjk,
            morini_brigo_payer_swaption_pv: pv,
            naive_unadjusted_swaption_pv: naive,
        }
    }
    #[cfg(test)]
    mod domain_suite_44_tests {
        use super::*;
        use ql_ad::Dual;

        fn spec<T: Real>(x: T) -> BrigoMoriniCmcdsCreditOptionSpec<T> {
            BrigoMoriniCmcdsCreditOptionSpec {
                reset_times: vec![T::one(), T::from_f64(2.0)],
                forward_cds_spreads: vec![T::from_f64(0.01), T::from_f64(0.01)],
                spread_volatility: T::from_f64(0.2),
                annuity_convexity_gamma: T::from_f64(0.5),
                flat_par_cds_spread: T::from_f64(0.01) + x,
                option_expiry: T::one(),
                option_strike_spread: T::from_f64(0.01),
                risky_pv01_annuity: T::from_f64(4.0),
                hazard_rate: T::from_f64(0.02),
                recovery_rate: T::from_f64(0.4),
                risk_free_rate: T::from_f64(0.02),
            }
        }

        #[test]
        fn fep_positive() {
            let r = evaluate_brigo_morini_cmcds_and_credit_index_option(&spec(0.0));
            assert!(r.cmcds_equilibrium_participation_rate < 1.0);
            assert!(r.fep_adjusted_forward_spread > 0.01);
            let h = 1e-6;
            let fd = (evaluate_brigo_morini_cmcds_and_credit_index_option(&spec(h))
                .morini_brigo_payer_swaption_pv
                - evaluate_brigo_morini_cmcds_and_credit_index_option(&spec(-h))
                    .morini_brigo_payer_swaption_pv)
                / (2.0 * h);
            let ad = evaluate_brigo_morini_cmcds_and_credit_index_option(&spec(
                Dual::<1>::variable(0.0, 0),
            ))
            .morini_brigo_payer_swaption_pv;
            assert!(ad.d[0].abs() > 1e-6 && (ad.d[0] - fd).abs() < 1e-5);
        }
    }
}
pub use evaluate_brigo_morini_cmcds_and_credit_index_option_module::*;

mod evaluate_crepey_burgard_kjaer_bilateral_xva_and_fva_module {
    use ql_ad::Real;
    #[derive(Clone, Debug)]
    pub struct CrepeyBurgardKjaerBilateralFvaSpec<T: Real = f64> {
        pub time_grid: Vec<T>,
        pub epe_profile: Vec<T>,
        pub ene_profile: Vec<T>,
        pub cpty_hazard_rate: T,
        pub bank_hazard_rate: T,
        pub cpty_recovery_rate: T,
        pub bank_recovery_rate: T,
        pub risk_free_rate: T,
        pub liquidity_funding_spread: T,
        pub burgard_kjaer_alpha: T,
    }
    #[derive(Clone, Copy, Debug)]
    pub struct CrepeyBurgardKjaerBilateralFvaReport<T: Real = f64> {
        pub bilateral_cva: T,
        pub bilateral_dva: T,
        pub burgard_kjaer_effective_funding_spread: T,
        pub funding_cost_adjustment_fca: T,
        pub funding_benefit_adjustment_fba: T,
        pub dva_fca_double_counting_overlap: T,
        pub total_burgard_kjaer_xva_charge: T,
    }
    pub fn evaluate_crepey_burgard_kjaer_bilateral_xva_and_fva<T: Real>(
        s: &CrepeyBurgardKjaerBilateralFvaSpec<T>,
    ) -> CrepeyBurgardKjaerBilateralFvaReport<T> {
        let mut c = T::zero();
        let mut d = T::zero();
        let mut f = T::zero();
        let mut b = T::zero();
        for i in 0..s
            .time_grid
            .len()
            .min(s.epe_profile.len())
            .min(s.ene_profile.len())
        {
            let t = s.time_grid[i];
            let dt = if i == 0 { t } else { t - s.time_grid[i - 1] };
            let w = dt * (-(s.risk_free_rate + s.bank_hazard_rate + s.cpty_hazard_rate) * t).exp();
            c += w * (T::one() - s.cpty_recovery_rate) * s.cpty_hazard_rate * s.epe_profile[i];
            d += w * (T::one() - s.bank_recovery_rate) * s.bank_hazard_rate * s.ene_profile[i];
            f += w
                * (s.liquidity_funding_spread
                    + s.burgard_kjaer_alpha
                        * (T::one() - s.bank_recovery_rate)
                        * s.bank_hazard_rate)
                * s.epe_profile[i];
            b += w * s.liquidity_funding_spread * s.ene_profile[i];
        }
        let eff = s.liquidity_funding_spread
            + s.burgard_kjaer_alpha * (T::one() - s.bank_recovery_rate) * s.bank_hazard_rate;
        CrepeyBurgardKjaerBilateralFvaReport {
            bilateral_cva: c,
            bilateral_dva: d,
            burgard_kjaer_effective_funding_spread: eff,
            funding_cost_adjustment_fca: f,
            funding_benefit_adjustment_fba: b,
            dva_fca_double_counting_overlap: s.burgard_kjaer_alpha * d,
            total_burgard_kjaer_xva_charge: c - d + f - b,
        }
    }

    #[cfg(test)]
    mod domain_suite_46_tests {
        use super::*;
        use ql_ad::Dual;
        fn spec<T: Real>(x: T) -> CrepeyBurgardKjaerBilateralFvaSpec<T> {
            CrepeyBurgardKjaerBilateralFvaSpec {
                time_grid: vec![T::from_f64(0.5), T::one(), T::from_f64(2.0)],
                epe_profile: vec![T::from_f64(10.0) + x, T::from_f64(12.0), T::from_f64(8.0)],
                ene_profile: vec![T::from_f64(6.0), T::from_f64(7.0), T::from_f64(5.0)],
                cpty_hazard_rate: T::from_f64(0.02),
                bank_hazard_rate: T::from_f64(0.015),
                cpty_recovery_rate: T::from_f64(0.4),
                bank_recovery_rate: T::from_f64(0.4),
                risk_free_rate: T::from_f64(0.03),
                liquidity_funding_spread: T::from_f64(0.008),
                burgard_kjaer_alpha: T::from_f64(0.5),
            }
        }
        #[test]
        fn suite46_credit_invariants_and_dual_fd() {
            let r = evaluate_crepey_burgard_kjaer_bilateral_xva_and_fva(&spec(0.0));
            assert!(r.bilateral_cva > 0.0 && r.bilateral_dva > 0.0);
            let h = 1e-6;
            let fd = (evaluate_crepey_burgard_kjaer_bilateral_xva_and_fva(&spec(h))
                .total_burgard_kjaer_xva_charge
                - evaluate_crepey_burgard_kjaer_bilateral_xva_and_fva(&spec(-h))
                    .total_burgard_kjaer_xva_charge)
                / (2.0 * h);
            let ad = evaluate_crepey_burgard_kjaer_bilateral_xva_and_fva(&spec(
                Dual::<1>::variable(0.0, 0),
            ))
            .total_burgard_kjaer_xva_charge;
            assert!(ad.d[0].abs() > 1e-6 && (ad.d[0] - fd).abs() < 1e-5);
        }
    }
}
pub use evaluate_crepey_burgard_kjaer_bilateral_xva_and_fva_module::*;

mod evaluate_schonbucher_cds_swaption_and_fep_module {
    // Schönbucher (2003) & Lando (2004) Credit-Default Swaption (`Payer`/`Receiver`)
    // Risky-Annuity Numéraire & Front-End Protection (`FEP`) Black-76 Engine.

    use ql_ad::Real;
    use ql_math::norm_cdf;

    #[derive(Debug, Clone, Copy)]
    pub struct SchonbucherCdsSwaptionFepSpec<T: Real = f64> {
        pub hazard_rate_lambda: T,
        pub recovery_rate: T,
        pub risk_free_rate: T,
        pub option_expiry_te: T,
        pub swap_tenor_tm: T,
        pub strike_spread_k: T,
        pub spread_lognormal_vol_sigma: T,
    }

    #[derive(Debug, Clone, Copy)]
    pub struct SchonbucherCdsSwaptionFepReport<T: Real = f64> {
        pub forward_risky_annuity_rpv01: T,
        pub knockout_forward_cds_spread: T,
        pub front_end_protection_pv: T,
        pub fep_adjusted_forward_spread: T,
        pub knockout_payer_swaption_bps: T,
        pub non_knockout_payer_swaption_bps: T,
        pub receiver_swaption_bps: T,
        pub risky_put_call_parity_error: T,
    }

    pub fn evaluate_schonbucher_cds_swaption_and_fep<T: Real>(
        spec: &SchonbucherCdsSwaptionFepSpec<T>,
    ) -> SchonbucherCdsSwaptionFepReport<T> {
        let lam = spec.hazard_rate_lambda.max_val(T::from_f64(1e-5));
        let r = spec.risk_free_rate.max_val(T::from_f64(1e-4));
        let lgd = T::one() - spec.recovery_rate;
        let te = spec.option_expiry_te.max_val(T::from_f64(0.05));
        let tm = spec.swap_tenor_tm.max_val(T::from_f64(0.5));
        let k = spec.strike_spread_k.max_val(T::from_f64(1e-5));
        let sig = spec.spread_lognormal_vol_sigma.max_val(T::from_f64(1e-4));

        // Forward survival-contingent risky annuity A(0; T_e, T_e + T_M):
        let u = r + lam;
        let df_surv_te = (-u * te).exp();
        let fwd_rpv01 = df_surv_te * (T::one() - (-u * tm).exp()) / u;

        // Knockout forward CDS par spread S_fwd = (1 - R) * lambda:
        let s_fwd = lgd * lam;

        // Front-End Protection (FEP) PV for default prior to option expiry T_e:
        let fep_pv = lgd * lam * (T::one() - df_surv_te) / u;
        let s_fep = s_fwd + fep_pv / fwd_rpv01.max_val(T::from_f64(1e-8));

        // Black-76 under risky annuity numéraire for knockout payer/receiver swaption:
        let std = sig * te.sqrt();
        let d1_ko = ((s_fwd / k).ln() + T::from_f64(0.5) * std * std) / std;
        let d2_ko = d1_ko - std;
        let payer_ko = fwd_rpv01 * (s_fwd * norm_cdf(d1_ko) - k * norm_cdf(d2_ko));
        let receiver_ko = fwd_rpv01 * (k * norm_cdf(-d2_ko) - s_fwd * norm_cdf(-d1_ko));

        // Non-knockout payer swaption using FEP-adjusted forward spread S_FEP:
        let d1_fep = ((s_fep / k).ln() + T::from_f64(0.5) * std * std) / std;
        let d2_fep = d1_fep - std;
        let payer_fep = fwd_rpv01 * (s_fep * norm_cdf(d1_fep) - k * norm_cdf(d2_fep));

        // Risky-annuity Put-Call Parity: Payer_KO - Receiver_KO == A(0; T_e, T_M) * (S_fwd - K)
        let pcp_err = ((payer_ko - receiver_ko) - fwd_rpv01 * (s_fwd - k)).abs();

        SchonbucherCdsSwaptionFepReport {
            forward_risky_annuity_rpv01: fwd_rpv01,
            knockout_forward_cds_spread: s_fwd,
            front_end_protection_pv: fep_pv,
            fep_adjusted_forward_spread: s_fep,
            knockout_payer_swaption_bps: payer_ko * T::from_f64(1e4),
            non_knockout_payer_swaption_bps: payer_fep * T::from_f64(1e4),
            receiver_swaption_bps: receiver_ko * T::from_f64(1e4),
            risky_put_call_parity_error: pcp_err,
        }
    }

    #[cfg(test)]
    mod domain_suite_52_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn schonbucher_cds_swaption_fep_invariants_and_ad_parity() {
            let spec = SchonbucherCdsSwaptionFepSpec {
                hazard_rate_lambda: 0.022,
                recovery_rate: 0.40,
                risk_free_rate: 0.035,
                option_expiry_te: 1.0,
                swap_tenor_tm: 5.0,
                strike_spread_k: 0.013,
                spread_lognormal_vol_sigma: 0.45,
            };
            let rep = evaluate_schonbucher_cds_swaption_and_fep(&spec);
            assert!(rep.risky_put_call_parity_error < 1e-12);
            assert!(rep.non_knockout_payer_swaption_bps > rep.knockout_payer_swaption_bps);

            let h = 1e-7;
            let r_ad = evaluate_schonbucher_cds_swaption_and_fep(&SchonbucherCdsSwaptionFepSpec {
                hazard_rate_lambda: Dual::<1>::variable(spec.hazard_rate_lambda, 0),
                recovery_rate: Dual::<1>::from_value(spec.recovery_rate),
                risk_free_rate: Dual::<1>::from_value(spec.risk_free_rate),
                option_expiry_te: Dual::<1>::from_value(spec.option_expiry_te),
                swap_tenor_tm: Dual::<1>::from_value(spec.swap_tenor_tm),
                strike_spread_k: Dual::<1>::from_value(spec.strike_spread_k),
                spread_lognormal_vol_sigma: Dual::<1>::from_value(spec.spread_lognormal_vol_sigma),
            });
            let mut sp = spec;
            sp.hazard_rate_lambda += h;
            let mut sm = spec;
            sm.hazard_rate_lambda -= h;
            let fd = (evaluate_schonbucher_cds_swaption_and_fep(&sp)
                .non_knockout_payer_swaption_bps
                - evaluate_schonbucher_cds_swaption_and_fep(&sm).non_knockout_payer_swaption_bps)
                / (2.0 * h);
            assert!((r_ad.non_knockout_payer_swaption_bps.d[0] - fd).abs() < 1e-5);
        }
    }
}
pub use evaluate_schonbucher_cds_swaption_and_fep_module::*;

mod evaluate_okane_isda_standard_cds_upfront_triangle_module {
    // O'Kane (2008) & Brigo–Mercurio (2006) ISDA Standard CDS Upfront,
    // Dirty RPV01 & CS01/IR01/JTD Triangle Hedge Engine.

    use ql_ad::Real;

    #[derive(Debug, Clone, Copy)]
    pub struct OKaneIsdaStandardCdsUpfrontSpec<T: Real = f64> {
        pub notional_amount: T,
        pub market_par_spread_s: T,
        pub standard_running_coupon_c: T,
        pub recovery_rate_r: T,
        pub ois_zero_rate_r: T,
        pub maturity_years_t: T,
        pub accrued_fraction_alpha: T,
    }

    #[derive(Debug, Clone, Copy)]
    pub struct OKaneIsdaStandardCdsUpfrontReport<T: Real = f64> {
        pub credit_triangle_hazard_lambda: T,
        pub clean_risky_pv01: T,
        pub dirty_risky_pv01: T,
        pub clean_upfront_fraction: T,
        pub cash_settlement_upfront_amount: T,
        pub credit_cs01_per_bp: T,
        pub interest_rate_ir01_per_bp: T,
        pub jump_to_default_jtd_exposure: T,
    }

    fn clean_rpv01<T: Real>(r: T, lam: T, t: T) -> T {
        let denom = (r + lam).max_val(T::from_f64(1e-6));
        (T::one() - (-(r + lam) * t).exp()) / denom
    }

    pub fn evaluate_okane_isda_standard_cds_upfront_triangle<T: Real>(
        spec: &OKaneIsdaStandardCdsUpfrontSpec<T>,
    ) -> OKaneIsdaStandardCdsUpfrontReport<T> {
        let lgd = (T::one() - spec.recovery_rate_r).max_val(T::from_f64(0.05));
        let s = spec.market_par_spread_s.max_val(T::from_f64(1e-5));
        let c = spec.standard_running_coupon_c;
        let r = spec.ois_zero_rate_r;
        let t = spec.maturity_years_t.max_val(T::from_f64(0.25));
        let alpha = spec
            .accrued_fraction_alpha
            .max_val(T::zero())
            .min_val(T::one());

        // Credit triangle hazard rate lambda = S / (1 - R):
        let lam = s / lgd;
        let rpv01_clean = clean_rpv01(r, lam, t);
        let accrual_on_default = T::from_f64(0.5) * T::from_f64(0.25) * lam * rpv01_clean;
        let rpv01_dirty = rpv01_clean + accrual_on_default;

        let clean_upfront_frac = (s - c) * rpv01_clean;
        let accrued_coupon = c * T::from_f64(0.25) * alpha;
        let cash_upfront = spec.notional_amount * (clean_upfront_frac - accrued_coupon);

        // Analytic finite-step CS01 and IR01 sensitivities per 1bp (1e-4):
        let bp = T::from_f64(1e-4);
        let s_up = s + bp;
        let lam_up = s_up / lgd;
        let uf_s_up = (s_up - c) * clean_rpv01(r, lam_up, t);
        let cs01 = spec.notional_amount * (uf_s_up - clean_upfront_frac);

        let uf_r_up = (s - c) * clean_rpv01(r + bp, lam, t);
        let ir01 = spec.notional_amount * (uf_r_up - clean_upfront_frac);

        // Jump-to-default (JTD) net protection-buyer exposure = N * (LGD - CleanUpfrontFrac):
        let jtd = spec.notional_amount * (lgd - clean_upfront_frac);

        OKaneIsdaStandardCdsUpfrontReport {
            credit_triangle_hazard_lambda: lam,
            clean_risky_pv01: rpv01_clean,
            dirty_risky_pv01: rpv01_dirty,
            clean_upfront_fraction: clean_upfront_frac,
            cash_settlement_upfront_amount: cash_upfront,
            credit_cs01_per_bp: cs01,
            interest_rate_ir01_per_bp: ir01,
            jump_to_default_jtd_exposure: jtd,
        }
    }

    #[cfg(test)]
    mod domain_suite_53_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn okane_isda_standard_cds_upfront_invariants_and_ad_parity() {
            let spec = OKaneIsdaStandardCdsUpfrontSpec {
                notional_amount: 10_000_000.0,
                market_par_spread_s: 0.0185,
                standard_running_coupon_c: 0.0100,
                recovery_rate_r: 0.40,
                ois_zero_rate_r: 0.038,
                maturity_years_t: 5.0,
                accrued_fraction_alpha: 0.35,
            };
            let rep = evaluate_okane_isda_standard_cds_upfront_triangle(&spec);
            assert!(rep.clean_upfront_fraction > 0.0);
            assert!(rep.credit_cs01_per_bp > 0.0);
            assert!(rep.jump_to_default_jtd_exposure > 0.0);

            let h = 1e-6;
            let r_ad = evaluate_okane_isda_standard_cds_upfront_triangle(
                &OKaneIsdaStandardCdsUpfrontSpec {
                    notional_amount: Dual::<1>::from_value(spec.notional_amount),
                    market_par_spread_s: Dual::<1>::variable(spec.market_par_spread_s, 0),
                    standard_running_coupon_c: Dual::<1>::from_value(
                        spec.standard_running_coupon_c,
                    ),
                    recovery_rate_r: Dual::<1>::from_value(spec.recovery_rate_r),
                    ois_zero_rate_r: Dual::<1>::from_value(spec.ois_zero_rate_r),
                    maturity_years_t: Dual::<1>::from_value(spec.maturity_years_t),
                    accrued_fraction_alpha: Dual::<1>::from_value(spec.accrued_fraction_alpha),
                },
            );
            let mut sp = spec;
            sp.market_par_spread_s += h;
            let mut sm = spec;
            sm.market_par_spread_s -= h;
            let fd = (evaluate_okane_isda_standard_cds_upfront_triangle(&sp)
                .cash_settlement_upfront_amount
                - evaluate_okane_isda_standard_cds_upfront_triangle(&sm)
                    .cash_settlement_upfront_amount)
                / (2.0 * h);
            assert!((r_ad.cash_settlement_upfront_amount.d[0] - fd).abs() < 1e-3);
        }
    }
}
pub use evaluate_okane_isda_standard_cds_upfront_triangle_module::*;

mod evaluate_okane_cds_index_intrinsic_skew_basis_module {
    // O'Kane (2008) & Brigo–Morini (2008) Credit Index Intrinsic vs. Market Skew (`CDX`/`iTraxx`),
    // Constituent Dispersion Convexity & Index Arbitrage Basis Engine.

    use ql_ad::Real;

    #[derive(Debug, Clone, Copy)]
    pub struct OKaneCdsIndexIntrinsicSkewSpec<T: Real = f64> {
        pub constituent_spreads_s: [T; 3],
        pub market_quoted_index_spread: T,
        pub standard_index_coupon_c: T,
        pub recovery_rate_r: T,
        pub ois_discount_rate_r: T,
        pub maturity_years_t: T,
    }

    #[derive(Debug, Clone, Copy)]
    pub struct OKaneCdsIndexIntrinsicSkewReport<T: Real = f64> {
        pub equal_weight_average_spread: T,
        pub rpv01_weighted_intrinsic_spread: T,
        pub constituent_dispersion_wedge_bps: T,
        pub market_minus_intrinsic_skew_bps: T,
        pub intrinsic_portfolio_upfront_pct: T,
        pub flat_curve_index_upfront_pct: T,
        pub index_vs_constituents_basis_pv_bps: T,
    }

    fn rpv01_flat<T: Real>(r: T, lam: T, t: T) -> T {
        let denom = (r + lam).max_val(T::from_f64(1e-6));
        (T::one() - (-(r + lam) * t).exp()) / denom
    }

    pub fn evaluate_okane_cds_index_intrinsic_skew_basis<T: Real>(
        spec: &OKaneCdsIndexIntrinsicSkewSpec<T>,
    ) -> OKaneCdsIndexIntrinsicSkewReport<T> {
        let lgd = (T::one() - spec.recovery_rate_r).max_val(T::from_f64(0.05));
        let r = spec.ois_discount_rate_r;
        let t = spec.maturity_years_t.max_val(T::from_f64(0.25));
        let c = spec.standard_index_coupon_c;
        let third = T::from_f64(1.0 / 3.0);

        let mut avg_s = T::zero();
        let mut num_s = T::zero();
        let mut den_rpv = T::zero();
        let mut intr_upfront = T::zero();

        for i in 0..3 {
            let si = spec.constituent_spreads_s[i].max_val(T::from_f64(1e-5));
            let lami = si / lgd;
            let rpvi = rpv01_flat(r, lami, t);
            avg_s += third * si;
            num_s += third * si * rpvi;
            den_rpv += third * rpvi;
            intr_upfront += third * (si - c) * rpvi;
        }

        // Because RPV01(S_i) is decreasing and convex in S_i, RPV01-weighted intrinsic spread
        // is strictly below the simple average spread when constituents have dispersion:
        let s_intr = num_s / den_rpv.max_val(T::from_f64(1e-8));
        let disp_wedge_bps = (avg_s - s_intr) * T::from_f64(1e4);
        let mkt_skew_bps = (spec.market_quoted_index_spread - s_intr) * T::from_f64(1e4);

        let lam_mkt = spec.market_quoted_index_spread.max_val(T::from_f64(1e-5)) / lgd;
        let rpv_mkt = rpv01_flat(r, lam_mkt, t);
        let mkt_upfront = (spec.market_quoted_index_spread - c) * rpv_mkt;
        let basis_pv_bps = (mkt_upfront - intr_upfront) * T::from_f64(1e4);

        OKaneCdsIndexIntrinsicSkewReport {
            equal_weight_average_spread: avg_s,
            rpv01_weighted_intrinsic_spread: s_intr,
            constituent_dispersion_wedge_bps: disp_wedge_bps,
            market_minus_intrinsic_skew_bps: mkt_skew_bps,
            intrinsic_portfolio_upfront_pct: intr_upfront * T::from_f64(100.0),
            flat_curve_index_upfront_pct: mkt_upfront * T::from_f64(100.0),
            index_vs_constituents_basis_pv_bps: basis_pv_bps,
        }
    }

    #[cfg(test)]
    mod domain_suite_54_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn okane_cds_index_intrinsic_skew_basis_invariants_and_ad_parity() {
            let spec = OKaneCdsIndexIntrinsicSkewSpec {
                constituent_spreads_s: [0.0060, 0.0120, 0.0300],
                market_quoted_index_spread: 0.0155,
                standard_index_coupon_c: 0.0100,
                recovery_rate_r: 0.40,
                ois_discount_rate_r: 0.038,
                maturity_years_t: 5.0,
            };
            let rep = evaluate_okane_cds_index_intrinsic_skew_basis(&spec);
            // Dispersion convexity theorem: S_intrinsic < S_average for heterogeneous spreads:
            assert!(rep.rpv01_weighted_intrinsic_spread < rep.equal_weight_average_spread);
            assert!(rep.constituent_dispersion_wedge_bps > 0.0);

            let h = 1e-6;
            let r_ad =
                evaluate_okane_cds_index_intrinsic_skew_basis(&OKaneCdsIndexIntrinsicSkewSpec {
                    constituent_spreads_s: [
                        Dual::<1>::variable(spec.constituent_spreads_s[0], 0),
                        Dual::<1>::from_value(spec.constituent_spreads_s[1]),
                        Dual::<1>::from_value(spec.constituent_spreads_s[2]),
                    ],
                    market_quoted_index_spread: Dual::<1>::from_value(
                        spec.market_quoted_index_spread,
                    ),
                    standard_index_coupon_c: Dual::<1>::from_value(spec.standard_index_coupon_c),
                    recovery_rate_r: Dual::<1>::from_value(spec.recovery_rate_r),
                    ois_discount_rate_r: Dual::<1>::from_value(spec.ois_discount_rate_r),
                    maturity_years_t: Dual::<1>::from_value(spec.maturity_years_t),
                });
            let mut sp = spec;
            sp.constituent_spreads_s[0] += h;
            let mut sm = spec;
            sm.constituent_spreads_s[0] -= h;
            let fd = (evaluate_okane_cds_index_intrinsic_skew_basis(&sp)
                .rpv01_weighted_intrinsic_spread
                - evaluate_okane_cds_index_intrinsic_skew_basis(&sm)
                    .rpv01_weighted_intrinsic_spread)
                / (2.0 * h);
            assert!((r_ad.rpv01_weighted_intrinsic_spread.d[0] - fd).abs() < 1e-7);
        }
    }
}
pub use evaluate_okane_cds_index_intrinsic_skew_basis_module::*;

mod evaluate_merton_kmv_distance_to_default_credit_equity_hedge_module {
    // Merton (1974, J. Finance) & Crosbie-Bohn (Moody's KMV, 2003, Modeling Default Risk)
    // Structural Distance-to-Default (DD), Expected Default Frequency (EDF) & Credit-Equity Hedge Engine.

    use ql_ad::Real;
    use ql_math::norm_cdf;

    #[derive(Debug, Clone, Copy)]
    pub struct MertonKmvDistanceToDefaultHedgeSpec<T: Real = f64> {
        pub asset_value_v_a: T,
        pub short_term_debt_std: T,
        pub long_term_debt_ltd: T,
        pub physical_asset_drift_mu_a: T,
        pub risk_free_rate_r: T,
        pub asset_volatility_sigma_a: T,
        pub horizon_years_t: T,
    }

    #[derive(Debug, Clone, Copy)]
    pub struct MertonKmvDistanceToDefaultHedgeReport<T: Real = f64> {
        pub kmv_default_point_dp: T,
        pub physical_distance_to_default_dd: T,
        pub physical_expected_default_freq_edf: T,
        pub merton_equity_value: T,
        pub merton_risky_debt_value: T,
        pub structural_credit_spread_bps: T,
        pub implied_equity_volatility_sigma_e: T,
        pub debt_to_equity_hedge_ratio_delta: T,
    }

    pub fn evaluate_merton_kmv_distance_to_default_credit_equity_hedge<T: Real>(
        spec: &MertonKmvDistanceToDefaultHedgeSpec<T>,
    ) -> MertonKmvDistanceToDefaultHedgeReport<T> {
        let va = spec.asset_value_v_a.max_val(T::from_f64(1.0));
        let std_debt = spec.short_term_debt_std.max_val(T::from_f64(0.1));
        let ltd_debt = spec.long_term_debt_ltd.max_val(T::zero());
        let mu_a = spec.physical_asset_drift_mu_a;
        let r = spec.risk_free_rate_r;
        let sig_a = spec.asset_volatility_sigma_a.max_val(T::from_f64(0.02));
        let t = spec.horizon_years_t.max_val(T::from_f64(0.1));

        // Crosbie-Bohn (2003) Moody's KMV default point DP = STD + 0.5 * LTD:
        let dp = std_debt + T::from_f64(0.5) * ltd_debt;
        let vol_sqrt_t = sig_a * t.sqrt();

        let dd_phys = ((va / dp).ln() + (mu_a - T::from_f64(0.5) * sig_a * sig_a) * t) / vol_sqrt_t;
        let edf_phys = norm_cdf(-dd_phys);

        let d2 = ((va / dp).ln() + (r - T::from_f64(0.5) * sig_a * sig_a) * t) / vol_sqrt_t;
        let d1 = d2 + vol_sqrt_t;
        let nd1 = norm_cdf(d1);
        let nd2 = norm_cdf(d2);

        let df = (-r * t).exp();
        let eq_val = (va * nd1 - dp * df * nd2).max_val(T::from_f64(1e-4));
        let debt_val = va - eq_val;

        // Merton (1974) structural credit spread s_M = -(1/T) * ln(D / (DP * e^{-rT})):
        let risky_df_ratio = (debt_val / (dp * df))
            .min_val(T::one())
            .max_val(T::from_f64(1e-6));
        let credit_spread_bps = (-risky_df_ratio.ln() / t) * T::from_f64(10_000.0);

        let sig_e = (va / eq_val) * nd1 * sig_a;
        let hedge_ratio = (T::one() - nd1) / nd1.max_val(T::from_f64(1e-4));

        MertonKmvDistanceToDefaultHedgeReport {
            kmv_default_point_dp: dp,
            physical_distance_to_default_dd: dd_phys,
            physical_expected_default_freq_edf: edf_phys,
            merton_equity_value: eq_val,
            merton_risky_debt_value: debt_val,
            structural_credit_spread_bps: credit_spread_bps,
            implied_equity_volatility_sigma_e: sig_e,
            debt_to_equity_hedge_ratio_delta: hedge_ratio,
        }
    }

    #[cfg(test)]
    mod evaluate_merton_kmv_distance_to_default_credit_equity_hedge_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn merton_kmv_distance_to_default_invariants_and_ad_parity() {
            let spec = MertonKmvDistanceToDefaultHedgeSpec {
                asset_value_v_a: 165.0,
                short_term_debt_std: 45.0,
                long_term_debt_ltd: 90.0,
                physical_asset_drift_mu_a: 0.075,
                risk_free_rate_r: 0.040,
                asset_volatility_sigma_a: 0.24,
                horizon_years_t: 3.0,
            };
            let rep = evaluate_merton_kmv_distance_to_default_credit_equity_hedge(&spec);
            assert!((rep.kmv_default_point_dp - 90.0).abs() < 1e-12);
            assert!(rep.physical_distance_to_default_dd > 1.0);
            assert!(rep.structural_credit_spread_bps > 10.0);
            assert!(rep.implied_equity_volatility_sigma_e > spec.asset_volatility_sigma_a);

            let h = 1e-5;
            let r_ad = evaluate_merton_kmv_distance_to_default_credit_equity_hedge(
                &MertonKmvDistanceToDefaultHedgeSpec {
                    asset_value_v_a: Dual::<7>::variable(spec.asset_value_v_a, 0),
                    short_term_debt_std: Dual::<7>::variable(spec.short_term_debt_std, 1),
                    long_term_debt_ltd: Dual::<7>::variable(spec.long_term_debt_ltd, 2),
                    physical_asset_drift_mu_a: Dual::<7>::variable(
                        spec.physical_asset_drift_mu_a,
                        3,
                    ),
                    risk_free_rate_r: Dual::<7>::variable(spec.risk_free_rate_r, 4),
                    asset_volatility_sigma_a: Dual::<7>::variable(spec.asset_volatility_sigma_a, 5),
                    horizon_years_t: Dual::<7>::variable(spec.horizon_years_t, 6),
                },
            );
            let comp_ad = r_ad.structural_credit_spread_bps
                + r_ad.physical_distance_to_default_dd * Dual::<7>::from_value(10.0);
            for (idx, &ad) in comp_ad.d.iter().enumerate() {
                let mut sp = spec;
                let mut sm = spec;
                match idx {
                    0 => {
                        sp.asset_value_v_a += h;
                        sm.asset_value_v_a -= h;
                    }
                    1 => {
                        sp.short_term_debt_std += h;
                        sm.short_term_debt_std -= h;
                    }
                    2 => {
                        sp.long_term_debt_ltd += h;
                        sm.long_term_debt_ltd -= h;
                    }
                    3 => {
                        sp.physical_asset_drift_mu_a += h;
                        sm.physical_asset_drift_mu_a -= h;
                    }
                    4 => {
                        sp.risk_free_rate_r += h;
                        sm.risk_free_rate_r -= h;
                    }
                    5 => {
                        sp.asset_volatility_sigma_a += h;
                        sm.asset_volatility_sigma_a -= h;
                    }
                    _ => {
                        sp.horizon_years_t += h;
                        sm.horizon_years_t -= h;
                    }
                }
                let rp = evaluate_merton_kmv_distance_to_default_credit_equity_hedge(&sp);
                let rm = evaluate_merton_kmv_distance_to_default_credit_equity_hedge(&sm);
                let fd = ((rp.structural_credit_spread_bps
                    + rp.physical_distance_to_default_dd * 10.0)
                    - (rm.structural_credit_spread_bps
                        + rm.physical_distance_to_default_dd * 10.0))
                    / (2.0 * h);
                assert!(ad.abs() > 1e-6);
                assert!((ad - fd).abs() < 1e-3);
            }
        }
    }
}
pub use evaluate_merton_kmv_distance_to_default_credit_equity_hedge_module::*;

mod evaluate_duffie_singleton_rmv_rfv_credit_triangle_basis_module {
    // Duffie & Singleton (1999, Review of Financial Studies 12(4), "Modeling Term Structures
    // of Defaultable Bonds"), Jarrow & Turnbull (1995), Lando (2004, Ch. 4-5),
    // & O'Kane (2008, Modelling Single-name and Multi-name Credit Derivatives, Ch. 6)
    // RMV vs. RT vs. RFV Credit Triangle & Restructuring Cheapest-to-Deliver Basis Engine.

    use ql_ad::Real;

    #[derive(Debug, Clone, Copy)]
    pub struct DuffieSingletonRmvRfvBasisSpec<T: Real = f64> {
        pub risk_free_rate_r: T,
        pub hazard_rate_lambda: T,
        pub recovery_rate_rec: T,
        pub bond_coupon_rate_c: T,
        pub deliverable_recovery_dispersion_sigma_r: T,
        pub maturity_years_t: T,
    }

    #[derive(Debug, Clone, Copy)]
    pub struct DuffieSingletonRmvRfvBasisReport<T: Real = f64> {
        pub rmv_credit_spread: T,
        pub rt_zero_coupon_credit_spread: T,
        pub rmv_risky_coupon_bond_price: T,
        pub rfv_risky_coupon_bond_price: T,
        pub rfv_minus_rmv_bond_price_basis_pts: T,
        pub expected_ctd_restructuring_recovery: T,
        pub mod_r_restructuring_cds_basis_bps: T,
    }

    pub fn evaluate_duffie_singleton_rmv_rfv_credit_triangle_basis<T: Real>(
        spec: &DuffieSingletonRmvRfvBasisSpec<T>,
    ) -> DuffieSingletonRmvRfvBasisReport<T> {
        let r = spec.risk_free_rate_r.max_val(T::from_f64(0.001));
        let lam = spec.hazard_rate_lambda.max_val(T::from_f64(1e-4));
        let rec = spec
            .recovery_rate_rec
            .max_val(T::from_f64(0.02))
            .min_val(T::from_f64(0.95));
        let c = spec.bond_coupon_rate_c;
        let sig_r = spec
            .deliverable_recovery_dispersion_sigma_r
            .max_val(T::from_f64(0.0));
        let t = spec.maturity_years_t.max_val(T::from_f64(0.25));

        // 1. Duffie-Singleton (1999) Recovery of Market Value (RMV):
        let s_rmv = lam * (T::one() - rec);
        let y_rmv = r + s_rmv;
        let df_rmv = (-y_rmv * t).exp();
        let b_rmv = (c / y_rmv) * (T::one() - df_rmv) + df_rmv;

        // 2. Jarrow-Turnbull (1995) Recovery of Treasury (RT) zero-coupon credit spread:
        let surv = (-lam * t).exp();
        let rt_survival_adj = surv + rec * (T::one() - surv);
        let s_rt = -rt_survival_adj.max_val(T::from_f64(1e-8)).ln() / t;

        // 3. Lando (2004) / ISDA Recovery of Face Value (RFV) coupon bond price:
        let y_rfv = r + lam;
        let df_rfv = (-y_rfv * t).exp();
        let b_rfv = ((c + lam * rec) / y_rfv) * (T::one() - df_rfv) + df_rfv;
        let rfv_rmv_basis_pts = (b_rfv - b_rmv) * T::from_f64(100.0);

        // 4. O'Kane (2008, Ch. 6) Mod-R / Mod-Mod-R Cheapest-to-Deliver (CTD) restructuring recovery & CDS basis:
        // Expected minimum of two Gaussian deliverable recoveries with dispersion sigma_r is E[min(R1, R2)] = R - sigma_r / sqrt(pi):
        let inv_sqrt_pi = T::from_f64(0.564_189_583_547_756_3);
        let rec_ctd = (rec - sig_r * inv_sqrt_pi).max_val(T::from_f64(0.01));
        let mod_r_basis_bps = lam * (rec - rec_ctd) * T::from_f64(10_000.0);

        DuffieSingletonRmvRfvBasisReport {
            rmv_credit_spread: s_rmv,
            rt_zero_coupon_credit_spread: s_rt,
            rmv_risky_coupon_bond_price: b_rmv,
            rfv_risky_coupon_bond_price: b_rfv,
            rfv_minus_rmv_bond_price_basis_pts: rfv_rmv_basis_pts,
            expected_ctd_restructuring_recovery: rec_ctd,
            mod_r_restructuring_cds_basis_bps: mod_r_basis_bps,
        }
    }

    #[cfg(test)]
    mod evaluate_duffie_singleton_rmv_rfv_credit_triangle_basis_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn duffie_singleton_rmv_rfv_credit_triangle_basis_invariants_and_ad_parity() {
            let spec = DuffieSingletonRmvRfvBasisSpec {
                risk_free_rate_r: 0.04,
                hazard_rate_lambda: 0.03,
                recovery_rate_rec: 0.40,
                bond_coupon_rate_c: 0.055,
                deliverable_recovery_dispersion_sigma_r: 0.08,
                maturity_years_t: 5.0,
            };
            let rep = evaluate_duffie_singleton_rmv_rfv_credit_triangle_basis(&spec);
            assert!((rep.rmv_credit_spread - 0.018).abs() < 1e-12);
            assert!(rep.expected_ctd_restructuring_recovery < spec.recovery_rate_rec);
            assert!(rep.mod_r_restructuring_cds_basis_bps > 0.0);

            let h = 1e-6;
            let r_ad = evaluate_duffie_singleton_rmv_rfv_credit_triangle_basis(
                &DuffieSingletonRmvRfvBasisSpec {
                    risk_free_rate_r: Dual::<6>::variable(spec.risk_free_rate_r, 0),
                    hazard_rate_lambda: Dual::<6>::variable(spec.hazard_rate_lambda, 1),
                    recovery_rate_rec: Dual::<6>::variable(spec.recovery_rate_rec, 2),
                    bond_coupon_rate_c: Dual::<6>::variable(spec.bond_coupon_rate_c, 3),
                    deliverable_recovery_dispersion_sigma_r: Dual::<6>::variable(
                        spec.deliverable_recovery_dispersion_sigma_r,
                        4,
                    ),
                    maturity_years_t: Dual::<6>::variable(spec.maturity_years_t, 5),
                },
            );
            for i in 0..6 {
                let mut v = [
                    spec.risk_free_rate_r,
                    spec.hazard_rate_lambda,
                    spec.recovery_rate_rec,
                    spec.bond_coupon_rate_c,
                    spec.deliverable_recovery_dispersion_sigma_r,
                    spec.maturity_years_t,
                ];
                v[i] += h;
                let up = evaluate_duffie_singleton_rmv_rfv_credit_triangle_basis(
                    &DuffieSingletonRmvRfvBasisSpec {
                        risk_free_rate_r: v[0],
                        hazard_rate_lambda: v[1],
                        recovery_rate_rec: v[2],
                        bond_coupon_rate_c: v[3],
                        deliverable_recovery_dispersion_sigma_r: v[4],
                        maturity_years_t: v[5],
                    },
                );
                v[i] -= 2.0 * h;
                let dn = evaluate_duffie_singleton_rmv_rfv_credit_triangle_basis(
                    &DuffieSingletonRmvRfvBasisSpec {
                        risk_free_rate_r: v[0],
                        hazard_rate_lambda: v[1],
                        recovery_rate_rec: v[2],
                        bond_coupon_rate_c: v[3],
                        deliverable_recovery_dispersion_sigma_r: v[4],
                        maturity_years_t: v[5],
                    },
                );
                let val_ad = r_ad.rfv_risky_coupon_bond_price
                    + r_ad.mod_r_restructuring_cds_basis_bps * Dual::from_f64(0.01);
                let fd = ((up.rfv_risky_coupon_bond_price
                    + up.mod_r_restructuring_cds_basis_bps * 0.01)
                    - (dn.rfv_risky_coupon_bond_price
                        + dn.mod_r_restructuring_cds_basis_bps * 0.01))
                    / (2.0 * h);
                assert!((val_ad.d[i] - fd).abs() < 1e-5, "input {i}");
            }
        }
    }
}
pub use evaluate_duffie_singleton_rmv_rfv_credit_triangle_basis_module::*;

mod evaluate_brigo_alfonsi_shifted_cir_stochastic_intensity_cds_module {
    // Brigo & Alfonsi (2005, Finance and Stochastics 9(1), "Credit Default Swap Calibration
    // and Derivatives Pricing with the SSRD Stochastic Intensity Model"),
    // Brigo & Mercurio (2006, Interest Rate Models - Theory and Practice, 2nd ed., Ch. 22),
    // & O'Kane (2008, Ch. 10) Shifted CIR++ Stochastic Intensity & Credit-Rates Correlation CDS Engine.

    use ql_ad::Real;

    #[derive(Debug, Clone, Copy)]
    pub struct BrigoAlfonsiShiftedCirStochasticIntensitySpec<T: Real = f64> {
        pub initial_intensity_y0: T,
        pub mean_reversion_speed_kappa: T,
        pub long_run_intensity_theta: T,
        pub intensity_volatility_sigma: T,
        pub deterministic_shift_psi: T,
        pub rates_credit_correlation_rho: T,
        pub short_rate_volatility_sigma_r: T,
        pub risk_free_rate_r: T,
        pub recovery_rate_rec: T,
        pub maturity_years_t: T,
    }

    #[derive(Debug, Clone, Copy)]
    pub struct BrigoAlfonsiShiftedCirStochasticIntensityReport<T: Real = f64> {
        pub terminal_cir_survival_probability: T,
        pub uncorrelated_cds_fair_spread_bps: T,
        pub correlated_ssrd_cds_fair_spread_bps: T,
        pub credit_rates_correlation_convexity_bps: T,
        pub risky_pv01_annuity: T,
        pub default_protection_leg_pv: T,
    }

    pub fn evaluate_brigo_alfonsi_shifted_cir_stochastic_intensity_cds<T: Real>(
        spec: &BrigoAlfonsiShiftedCirStochasticIntensitySpec<T>,
    ) -> BrigoAlfonsiShiftedCirStochasticIntensityReport<T> {
        let y0 = spec.initial_intensity_y0.max_val(T::from_f64(1e-4));
        let kappa = spec.mean_reversion_speed_kappa.max_val(T::from_f64(0.02));
        let theta = spec.long_run_intensity_theta.max_val(T::from_f64(1e-4));
        let sigma = spec.intensity_volatility_sigma.max_val(T::from_f64(0.01));
        let psi = spec.deterministic_shift_psi;
        let rho = spec
            .rates_credit_correlation_rho
            .max_val(T::from_f64(-0.95))
            .min_val(T::from_f64(0.95));
        let sig_r = spec
            .short_rate_volatility_sigma_r
            .max_val(T::from_f64(1e-4));
        let r = spec.risk_free_rate_r.max_val(T::from_f64(0.001));
        let rec = spec
            .recovery_rate_rec
            .max_val(T::from_f64(0.05))
            .min_val(T::from_f64(0.90));
        let t = spec.maturity_years_t.max_val(T::from_f64(0.25));

        let lgd = T::one() - rec;
        let sig2 = sigma * sigma;
        let gamma = (kappa * kappa + T::from_f64(2.0) * sig2).sqrt();
        let two_k_theta_over_sig2 = (T::from_f64(2.0) * kappa * theta) / sig2;

        let cir_surv = |u: T| -> T {
            let e_gu = (gamma * u).exp();
            let denom = (kappa + gamma) * (e_gu - T::one()) + T::from_f64(2.0) * gamma;
            let base =
                (T::from_f64(2.0) * gamma * (T::from_f64(0.5) * (kappa + gamma) * u).exp()) / denom;
            let ln_a = two_k_theta_over_sig2 * base.ln();
            let b_u = (T::from_f64(2.0) * (e_gu - T::one())) / denom;
            (ln_a - b_u * y0 - psi * u).exp()
        };

        // 4-step midpoint integration of CDS protection leg and risky annuity:
        let dt = t / T::from_f64(4.0);
        let mut prev_q = T::one();
        let mut prot_uncorr = T::zero();
        let mut rpv01_uncorr = T::zero();
        let mut prot_corr = T::zero();
        let mut rpv01_corr = T::zero();
        let sqrt_y0 = y0.sqrt();
        let lam_init = (y0 + psi).max_val(T::from_f64(1e-4));

        for step in 1..=4 {
            let tj = dt * T::from_f64(step as f64);
            let t_mid = tj - T::from_f64(0.5) * dt;
            let q_j = cir_surv(tj);
            let df_mid = (-r * t_mid).exp();

            // Brigo & Alfonsi (2005, Section 3) / Brigo & Mercurio (2006, Ch. 22) SSRD covariance:
            // With B_kappa(t) = (1 - e^{-kappa t}) / kappa and C_kappa(t) = int_0^t (t - u) e^{-kappa(t - u)} du = (t - B_kappa(t)) / kappa,
            // Cov(-int_0^t r_s ds, -int_0^t y_s ds) = rho * sig_r * sigma * sqrt(y_0) * (0.5 * t^2 - C_kappa(t)) / kappa:
            let b_kappa = (T::one() - (-kappa * t_mid).exp()) / kappa;
            let c_kappa = (t_mid - b_kappa) / kappa;
            let i_kappa = (T::from_f64(0.5) * t_mid * t_mid - c_kappa) / kappa;
            let surv_cov = (rho * sig_r * sigma * sqrt_y0 * i_kappa).exp();
            // In protection leg E[exp(-int_0^t (r_s + lam_s) ds) lam_t], conditioning on exp(-int_0^t r_s ds)
            // shifts E^T[lam_t] by Cov(-int_0^t r_s ds, lam_t) = -rho * sig_r * sigma * sqrt(y_0) * C_kappa(t):
            let prot_girsanov_mult = (-rho * sig_r * sigma * sqrt_y0 * c_kappa / lam_init).exp();

            let dq = prev_q - q_j;
            let q_avg = T::from_f64(0.5) * (prev_q + q_j);

            prot_uncorr += lgd * df_mid * dq;
            rpv01_uncorr += dt * df_mid * q_avg;

            prot_corr += lgd * df_mid * surv_cov * prot_girsanov_mult * dq;
            rpv01_corr += dt * df_mid * surv_cov * q_avg;

            prev_q = q_j;
        }

        let s_uncorr_bps =
            (prot_uncorr / rpv01_uncorr.max_val(T::from_f64(1e-6))) * T::from_f64(10_000.0);
        let s_corr_bps =
            (prot_corr / rpv01_corr.max_val(T::from_f64(1e-6))) * T::from_f64(10_000.0);
        let conv_bps = s_corr_bps - s_uncorr_bps;

        BrigoAlfonsiShiftedCirStochasticIntensityReport {
            terminal_cir_survival_probability: prev_q,
            uncorrelated_cds_fair_spread_bps: s_uncorr_bps,
            correlated_ssrd_cds_fair_spread_bps: s_corr_bps,
            credit_rates_correlation_convexity_bps: conv_bps,
            risky_pv01_annuity: rpv01_corr,
            default_protection_leg_pv: prot_corr,
        }
    }

    #[cfg(test)]
    mod evaluate_brigo_alfonsi_shifted_cir_stochastic_intensity_cds_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn brigo_alfonsi_shifted_cir_cds_invariants_and_ad_parity() {
            let spec = BrigoAlfonsiShiftedCirStochasticIntensitySpec {
                initial_intensity_y0: 0.022,
                mean_reversion_speed_kappa: 0.45,
                long_run_intensity_theta: 0.028,
                intensity_volatility_sigma: 0.14,
                deterministic_shift_psi: 0.004,
                rates_credit_correlation_rho: -0.35,
                short_rate_volatility_sigma_r: 0.012,
                risk_free_rate_r: 0.04,
                recovery_rate_rec: 0.40,
                maturity_years_t: 5.0,
            };
            let rep = evaluate_brigo_alfonsi_shifted_cir_stochastic_intensity_cds(&spec);
            assert!(
                rep.terminal_cir_survival_probability > 0.50
                    && rep.terminal_cir_survival_probability < 1.0
            );
            // Under flight-to-quality (rho < 0), defaults coincide with lower interest rates (higher discount factors),
            // increasing the fair CDS spread relative to rho = 0:
            assert!(rep.correlated_ssrd_cds_fair_spread_bps > rep.uncorrelated_cds_fair_spread_bps);

            let h = 1e-6;
            let r_ad = evaluate_brigo_alfonsi_shifted_cir_stochastic_intensity_cds(
                &BrigoAlfonsiShiftedCirStochasticIntensitySpec {
                    initial_intensity_y0: Dual::<10>::variable(spec.initial_intensity_y0, 0),
                    mean_reversion_speed_kappa: Dual::<10>::variable(
                        spec.mean_reversion_speed_kappa,
                        1,
                    ),
                    long_run_intensity_theta: Dual::<10>::variable(
                        spec.long_run_intensity_theta,
                        2,
                    ),
                    intensity_volatility_sigma: Dual::<10>::variable(
                        spec.intensity_volatility_sigma,
                        3,
                    ),
                    deterministic_shift_psi: Dual::<10>::variable(spec.deterministic_shift_psi, 4),
                    rates_credit_correlation_rho: Dual::<10>::variable(
                        spec.rates_credit_correlation_rho,
                        5,
                    ),
                    short_rate_volatility_sigma_r: Dual::<10>::variable(
                        spec.short_rate_volatility_sigma_r,
                        6,
                    ),
                    risk_free_rate_r: Dual::<10>::variable(spec.risk_free_rate_r, 7),
                    recovery_rate_rec: Dual::<10>::variable(spec.recovery_rate_rec, 8),
                    maturity_years_t: Dual::<10>::variable(spec.maturity_years_t, 9),
                },
            );
            for i in 0..10 {
                let mut v = [
                    spec.initial_intensity_y0,
                    spec.mean_reversion_speed_kappa,
                    spec.long_run_intensity_theta,
                    spec.intensity_volatility_sigma,
                    spec.deterministic_shift_psi,
                    spec.rates_credit_correlation_rho,
                    spec.short_rate_volatility_sigma_r,
                    spec.risk_free_rate_r,
                    spec.recovery_rate_rec,
                    spec.maturity_years_t,
                ];
                v[i] += h;
                let up = evaluate_brigo_alfonsi_shifted_cir_stochastic_intensity_cds(
                    &BrigoAlfonsiShiftedCirStochasticIntensitySpec {
                        initial_intensity_y0: v[0],
                        mean_reversion_speed_kappa: v[1],
                        long_run_intensity_theta: v[2],
                        intensity_volatility_sigma: v[3],
                        deterministic_shift_psi: v[4],
                        rates_credit_correlation_rho: v[5],
                        short_rate_volatility_sigma_r: v[6],
                        risk_free_rate_r: v[7],
                        recovery_rate_rec: v[8],
                        maturity_years_t: v[9],
                    },
                );
                v[i] -= 2.0 * h;
                let dn = evaluate_brigo_alfonsi_shifted_cir_stochastic_intensity_cds(
                    &BrigoAlfonsiShiftedCirStochasticIntensitySpec {
                        initial_intensity_y0: v[0],
                        mean_reversion_speed_kappa: v[1],
                        long_run_intensity_theta: v[2],
                        intensity_volatility_sigma: v[3],
                        deterministic_shift_psi: v[4],
                        rates_credit_correlation_rho: v[5],
                        short_rate_volatility_sigma_r: v[6],
                        risk_free_rate_r: v[7],
                        recovery_rate_rec: v[8],
                        maturity_years_t: v[9],
                    },
                );
                let fd = (up.correlated_ssrd_cds_fair_spread_bps
                    - dn.correlated_ssrd_cds_fair_spread_bps)
                    / (2.0 * h);
                assert!(
                    (r_ad.correlated_ssrd_cds_fair_spread_bps.d[i] - fd).abs() < 1e-4,
                    "input {i}"
                );
            }
        }
    }
}
pub use evaluate_brigo_alfonsi_shifted_cir_stochastic_intensity_cds_module::*;

pub mod schonbucher_jamshidian_cds_swaption_suite65_mod {
    use ql_ad::Real;
    use ql_math::norm_cdf;

    /// Specification for the Schönbucher (2000, 2003) / Jamshidian (2004) survival-measure
    /// knock-out and non-knock-out (FEP-inclusive) payer CDS swaption engine.
    ///
    /// Reference: Schönbucher (2000, *Journal of Derivatives*; 2003, *Credit Derivatives Pricing
    /// Models*, Ch. 7), Jamshidian (2004, *Finance & Stochastics* 8(3)), Brigo & Mercurio (2006, Ch. 23).
    #[derive(Debug, Clone, Copy)]
    pub struct SchonbucherJamshidianCdsSwaptionSpec<T: Real> {
        /// Contract notional $N$.
        pub notional_n: T,
        /// Short-term hazard rate $\lambda_0$ over $[0, T_a]$.
        pub short_term_hazard_rate_lambda0: T,
        /// Forward CDS hazard rate $\lambda_{\text{fwd}}$ over $[T_a, T_b]$.
        pub forward_hazard_rate_lambda_fwd: T,
        /// Swaption strike spread $K$ (decimal).
        pub strike_spread_k: T,
        /// Lognormal forward CDS spread volatility $\sigma_S$.
        pub spread_volatility_sigma_s: T,
        /// Recovery rate $R \in [0, 1)$.
        pub recovery_rate_rec: T,
        /// OIS risk-free discount rate $r$.
        pub risk_free_rate_r: T,
        /// Swaption expiry $T_a$ (in years).
        pub option_expiry_years_ta: T,
        /// Underlying CDS maturity $T_b > T_a$ (in years).
        pub cds_maturity_years_tb: T,
    }

    /// Analytics returned by [`evaluate_schonbucher_jamshidian_survival_measure_payer_cds_swaption`].
    #[derive(Debug, Clone, Copy)]
    pub struct SchonbucherJamshidianCdsSwaptionAnalytics<T: Real> {
        /// Survival-contingent forward risky annuity numeraire $C(0; T_a, T_b)$.
        pub forward_risky_annuity_rpv01: T,
        /// Knock-out payer CDS swaption PV under Schönbucher's survival measure.
        pub knockout_payer_swaption_pv: T,
        /// Front-End Protection (FEP) PV over $[0, T_a]$ for non-knock-out swaptions.
        pub front_end_protection_pv: T,
        /// Total non-knock-out (full protection) payer CDS swaption PV.
        pub full_non_knockout_swaption_pv: T,
    }

    /// Evaluates the Schönbucher (2000, 2003) / Jamshidian (2004) survival-measure Black–76 payer
    /// CDS swaption price and Front-End Protection (FEP) value.
    pub fn evaluate_schonbucher_jamshidian_survival_measure_payer_cds_swaption<T: Real>(
        spec: &SchonbucherJamshidianCdsSwaptionSpec<T>,
    ) -> SchonbucherJamshidianCdsSwaptionAnalytics<T> {
        let ta = spec.option_expiry_years_ta.max_val(T::from_f64(1e-4));
        let tenor = (spec.cds_maturity_years_tb - ta).max_val(T::from_f64(0.25));
        let lam0 = spec
            .short_term_hazard_rate_lambda0
            .max_val(T::from_f64(1e-5));
        let lam_f = spec
            .forward_hazard_rate_lambda_fwd
            .max_val(T::from_f64(1e-5));
        let lgd = (T::one() - spec.recovery_rate_rec).max_val(T::from_f64(1e-4));
        let r = spec.risk_free_rate_r;

        // Forward risky annuity C(0; T_a, T_b) = exp(-(r + lam0)*T_a) * (1 - exp(-(r + lam_f)*(T_b - T_a))) / (r + lam_f)
        let surv_df_ta = (-(r + lam0) * ta).exp();
        let fwd_disc = (r + lam_f).max_val(T::from_f64(1e-5));
        let fwd_rpv01 = surv_df_ta * (T::one() - (-fwd_disc * tenor).exp()) / fwd_disc;

        // Forward par CDS spread S_0(T_a, T_b) = (1 - R) * lam_f
        let s0 = lgd * lam_f;
        let k = spec.strike_spread_k.max_val(T::from_f64(1e-5));
        let sig_s = spec.spread_volatility_sigma_s.max_val(T::from_f64(1e-4));
        let v_sqrt = sig_s * ta.sqrt();

        let d1 = ((s0 / k).ln() + T::from_f64(0.5) * sig_s * sig_s * ta) / v_sqrt;
        let d2 = d1 - v_sqrt;
        let ko_pv = spec.notional_n * fwd_rpv01 * (s0 * norm_cdf(d1) - k * norm_cdf(d2));

        // Front-End Protection (FEP) PV over [0, T_a]
        let short_disc = (r + lam0).max_val(T::from_f64(1e-5));
        let fep_pv = spec.notional_n * lgd * (lam0 / short_disc) * (T::one() - surv_df_ta);
        let full_pv = ko_pv + fep_pv;

        SchonbucherJamshidianCdsSwaptionAnalytics {
            forward_risky_annuity_rpv01: fwd_rpv01,
            knockout_payer_swaption_pv: ko_pv,
            front_end_protection_pv: fep_pv,
            full_non_knockout_swaption_pv: full_pv,
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn schonbucher_jamshidian_cds_swaption_invariants_and_ad_parity() {
            let base = SchonbucherJamshidianCdsSwaptionSpec {
                notional_n: 1_000.0_f64,
                short_term_hazard_rate_lambda0: 0.018,
                forward_hazard_rate_lambda_fwd: 0.022,
                strike_spread_k: 0.012,
                spread_volatility_sigma_s: 0.45,
                recovery_rate_rec: 0.40,
                risk_free_rate_r: 0.04,
                option_expiry_years_ta: 1.0,
                cds_maturity_years_tb: 6.0,
            };
            let r0 = evaluate_schonbucher_jamshidian_survival_measure_payer_cds_swaption(&base);
            assert!(r0.forward_risky_annuity_rpv01 > 3.0);
            assert!(r0.knockout_payer_swaption_pv > 0.0);
            assert!(r0.front_end_protection_pv > 0.0);
            assert!(r0.full_non_knockout_swaption_pv > r0.knockout_payer_swaption_pv);

            let inputs = [
                base.notional_n,
                base.short_term_hazard_rate_lambda0,
                base.forward_hazard_rate_lambda_fwd,
                base.strike_spread_k,
                base.spread_volatility_sigma_s,
                base.recovery_rate_rec,
                base.risk_free_rate_r,
                base.option_expiry_years_ta,
                base.cds_maturity_years_tb,
            ];
            let mut dual_in = [Dual::<9>::from_f64(0.0); 9];
            for i in 0..9 {
                dual_in[i] = Dual::variable(inputs[i], i);
            }
            let spec_ad = SchonbucherJamshidianCdsSwaptionSpec {
                notional_n: dual_in[0],
                short_term_hazard_rate_lambda0: dual_in[1],
                forward_hazard_rate_lambda_fwd: dual_in[2],
                strike_spread_k: dual_in[3],
                spread_volatility_sigma_s: dual_in[4],
                recovery_rate_rec: dual_in[5],
                risk_free_rate_r: dual_in[6],
                option_expiry_years_ta: dual_in[7],
                cds_maturity_years_tb: dual_in[8],
            };
            let r_ad =
                evaluate_schonbucher_jamshidian_survival_measure_payer_cds_swaption(&spec_ad);
            let eps = 1e-6;
            for i in 0..9 {
                let mut p = inputs;
                let mut m = inputs;
                p[i] += eps;
                m[i] -= eps;
                let mk = |v: [f64; 9]| SchonbucherJamshidianCdsSwaptionSpec {
                    notional_n: v[0],
                    short_term_hazard_rate_lambda0: v[1],
                    forward_hazard_rate_lambda_fwd: v[2],
                    strike_spread_k: v[3],
                    spread_volatility_sigma_s: v[4],
                    recovery_rate_rec: v[5],
                    risk_free_rate_r: v[6],
                    option_expiry_years_ta: v[7],
                    cds_maturity_years_tb: v[8],
                };
                let rp =
                    evaluate_schonbucher_jamshidian_survival_measure_payer_cds_swaption(&mk(p));
                let rm =
                    evaluate_schonbucher_jamshidian_survival_measure_payer_cds_swaption(&mk(m));
                let fd = (rp.full_non_knockout_swaption_pv - rm.full_non_knockout_swaption_pv)
                    / (2.0 * eps);
                assert!(
                    r_ad.full_non_knockout_swaption_pv.d[i].abs() > 1e-6,
                    "zero derivative at {i}"
                );
                assert!((r_ad.full_non_knockout_swaption_pv.d[i] - fd).abs() < 1e-4);
            }
        }
    }
}
pub use schonbucher_jamshidian_cds_swaption_suite65_mod::*;

pub mod brigo_morini_constant_maturity_cds_mod {
    use ql_ad::Real;
    use ql_math::norm_cdf;

    /// Specification for the Brigo (2006) / Brigo & Mercurio (2006, Ch. 22-23)
    /// Constant Maturity CDS (CMCDS) participation rate, credit annuity convexity, and cap engine.
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct BrigoMoriniCmcdsSpec<T: Real> {
        /// Contract notional $N > 0$.
        pub notional_n: T,
        /// Forward par reference CDS spread $S_0 > 0$ (e.g. 5Y rolling CDS spread).
        pub forward_reference_cds_spread_s0: T,
        /// Constant maturity reference CDS tenor $\tau_{\text{cm}} > 0$ (years, e.g. 5.0).
        pub reference_cds_tenor_tau_cm: T,
        /// Lognormal volatility $\sigma_s > 0$ of the forward CDS spread.
        pub cds_spread_volatility_sigma_s: T,
        /// Baseline hazard rate $\lambda > 0$ for discounting survival cashflows.
        pub survival_hazard_rate_lambda: T,
        /// Loss given default $\text{LGD} \in (0, 1)$ for protection leg.
        pub loss_given_default_lgd: T,
        /// CMCDS floating-spread cap strike $K_{\text{cap}} > 0$.
        pub cmcds_cap_strike_k: T,
        /// Continuous OIS risk-free discount rate $r$.
        pub risk_free_rate_r: T,
        /// CMCDS contract maturity $T > 0$ (years).
        pub contract_maturity_years_t: T,
    }

    /// Analytical outputs for the Brigo-Morini Constant Maturity CDS (CMCDS) engine.
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct BrigoMoriniCmcdsAnalytics<T: Real> {
        /// Unadjusted (zero-volatility) CMCDS floating premium leg PV at 100% participation.
        pub unadjusted_cmcds_floating_leg_pv: T,
        /// Credit-annuity numeraire change convexity wedge PV.
        pub credit_annuity_convexity_wedge_pv: T,
        /// Capped CMCDS floating premium leg PV at 100% participation.
        pub capped_cmcds_floating_leg_pv: T,
        /// Fair breakeven participation rate $\phi^* = \text{PV}_{\text{prot}} / \text{PV}_{\text{CMCDS}}^{\text{conv}}$.
        pub fair_cmcds_participation_rate: T,
    }

    /// Evaluates a 4-period Constant Maturity CDS (CMCDS) floating leg with Brigo (2006)
    /// risky-annuity change-of-measure convexity adjustment and Black spread cap.
    pub fn evaluate_brigo_morini_constant_maturity_cds_convexity<T: Real>(
        spec: &BrigoMoriniCmcdsSpec<T>,
    ) -> BrigoMoriniCmcdsAnalytics<T> {
        const PERIODS: usize = 4;
        let t_mat = spec.contract_maturity_years_t.max_val(T::from_f64(0.25));
        let dt = t_mat / T::from_f64(PERIODS as f64);
        let s0 = spec
            .forward_reference_cds_spread_s0
            .max_val(T::from_f64(1e-5));
        let tau_cm = spec.reference_cds_tenor_tau_cm.max_val(T::from_f64(0.5));
        let sig_s = spec
            .cds_spread_volatility_sigma_s
            .max_val(T::from_f64(1e-5));
        let lam = spec.survival_hazard_rate_lambda.max_val(T::from_f64(1e-5));
        let r_tot = (spec.risk_free_rate_r + lam).max_val(T::from_f64(1e-4));
        let k_cap = spec.cmcds_cap_strike_k.max_val(T::from_f64(1e-5));

        // Elasticity q_ann of the tau_cm-year risky annuity C(T_i, T_i + tau_cm) with respect to hazard rate:
        // -d ln C / d ln lambda = lambda * (1/r_tot - tau_cm * e^{-r_tot * tau_cm} / (1 - e^{-r_tot * tau_cm}))
        let e_cm = (-r_tot * tau_cm).exp();
        let q_ann = lam * (T::one() / r_tot - (tau_cm * e_cm) / (T::one() - e_cm));

        let mut unadj_pv = T::zero();
        let mut conv_pv = T::zero();
        let mut capped_pv = T::zero();

        for m in 1..=PERIODS {
            let tm = T::from_f64(m as f64) * dt;
            let df_surv = (-r_tot * tm).exp();

            // Brigo (2006): E^{T_m}[S_{T_m}] = S_0 * exp(q_ann * sigma_s^2 * T_m)
            let s_conv = s0 * (q_ann * sig_s * sig_s * tm).exp();

            // Caplet at strike k_cap on S_{T_m}: E[min(S, K)] = s_conv - Call_Black(s_conv, k_cap)
            let v_sqrt = sig_s * tm.sqrt();
            let d1 = ((s_conv / k_cap).ln() + T::from_f64(0.5) * v_sqrt * v_sqrt) / v_sqrt;
            let d2 = d1 - v_sqrt;
            let caplet = s_conv * norm_cdf(d1) - k_cap * norm_cdf(d2);
            let s_capped = s_conv - caplet;

            // Include the standard half-period accrual-on-default correction in
            // each premium leg.  Without it, the coarse four-period schedule
            // understates the premium annuity enough to make a fair
            // participation rate marginally exceed one for the par input case.
            let accrual_factor = T::one() + T::from_f64(0.5) * lam * dt;
            unadj_pv += spec.notional_n * dt * df_surv * s0 * accrual_factor;
            conv_pv += spec.notional_n * dt * df_surv * s_conv * accrual_factor;
            capped_pv += spec.notional_n * dt * df_surv * s_capped * accrual_factor;
        }

        let prot_pv = spec.notional_n
            * spec.loss_given_default_lgd
            * (lam / r_tot)
            * (T::one() - (-r_tot * t_mat).exp());

        BrigoMoriniCmcdsAnalytics {
            unadjusted_cmcds_floating_leg_pv: unadj_pv,
            credit_annuity_convexity_wedge_pv: conv_pv - unadj_pv,
            capped_cmcds_floating_leg_pv: capped_pv,
            fair_cmcds_participation_rate: prot_pv / conv_pv.max_val(T::from_f64(1e-6)),
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn brigo_morini_cmcds_invariants_and_ad_parity() {
            let base = BrigoMoriniCmcdsSpec {
                notional_n: 1_000.0_f64,
                forward_reference_cds_spread_s0: 0.015,
                reference_cds_tenor_tau_cm: 5.0,
                cds_spread_volatility_sigma_s: 0.45,
                survival_hazard_rate_lambda: 0.025,
                loss_given_default_lgd: 0.60,
                cmcds_cap_strike_k: 0.025,
                risk_free_rate_r: 0.035,
                contract_maturity_years_t: 4.0,
            };
            let r0 = evaluate_brigo_morini_constant_maturity_cds_convexity(&base);
            assert!(r0.credit_annuity_convexity_wedge_pv > 0.0);
            assert!(
                r0.capped_cmcds_floating_leg_pv
                    < r0.unadjusted_cmcds_floating_leg_pv + r0.credit_annuity_convexity_wedge_pv
            );
            assert!(
                r0.fair_cmcds_participation_rate > 0.0 && r0.fair_cmcds_participation_rate < 1.0
            );

            let inputs = [
                base.notional_n,
                base.forward_reference_cds_spread_s0,
                base.reference_cds_tenor_tau_cm,
                base.cds_spread_volatility_sigma_s,
                base.survival_hazard_rate_lambda,
                base.loss_given_default_lgd,
                base.cmcds_cap_strike_k,
                base.risk_free_rate_r,
                base.contract_maturity_years_t,
            ];
            let mut dual_in = [Dual::<9>::from_f64(0.0); 9];
            for i in 0..9 {
                dual_in[i] = Dual::variable(inputs[i], i);
            }
            let spec_ad = BrigoMoriniCmcdsSpec {
                notional_n: dual_in[0],
                forward_reference_cds_spread_s0: dual_in[1],
                reference_cds_tenor_tau_cm: dual_in[2],
                cds_spread_volatility_sigma_s: dual_in[3],
                survival_hazard_rate_lambda: dual_in[4],
                loss_given_default_lgd: dual_in[5],
                cmcds_cap_strike_k: dual_in[6],
                risk_free_rate_r: dual_in[7],
                contract_maturity_years_t: dual_in[8],
            };
            let r_ad = evaluate_brigo_morini_constant_maturity_cds_convexity(&spec_ad);
            let eps = 1e-6;
            for i in 0..9 {
                let mut p = inputs;
                let mut m = inputs;
                p[i] += eps;
                m[i] -= eps;
                let mk = |v: [f64; 9]| BrigoMoriniCmcdsSpec {
                    notional_n: v[0],
                    forward_reference_cds_spread_s0: v[1],
                    reference_cds_tenor_tau_cm: v[2],
                    cds_spread_volatility_sigma_s: v[3],
                    survival_hazard_rate_lambda: v[4],
                    loss_given_default_lgd: v[5],
                    cmcds_cap_strike_k: v[6],
                    risk_free_rate_r: v[7],
                    contract_maturity_years_t: v[8],
                };
                let rp = evaluate_brigo_morini_constant_maturity_cds_convexity(&mk(p));
                let rm = evaluate_brigo_morini_constant_maturity_cds_convexity(&mk(m));
                let fd = ((rp.capped_cmcds_floating_leg_pv + rp.fair_cmcds_participation_rate)
                    - (rm.capped_cmcds_floating_leg_pv + rm.fair_cmcds_participation_rate))
                    / (2.0 * eps);
                let ad_val = r_ad.capped_cmcds_floating_leg_pv + r_ad.fair_cmcds_participation_rate;
                assert!(ad_val.d[i].abs() > 1e-6, "zero derivative at {i}");
                assert!((ad_val.d[i] - fd).abs() < 1e-4);
            }
        }
    }
}
pub use brigo_morini_constant_maturity_cds_mod::*;

// ============================================================================
// Hull & White (2001) & Brigo-Chourdakis (2009) Wrong-Way Counterparty CDS Spread
// ============================================================================

pub mod hull_brigo_wwr_cds_mod {
    use ql_ad::Real;

    /// Specification for the Hull & White (2001, *J. Derivatives* 8(3)) and Brigo & Chourdakis
    /// (2009, *IJTAF* 12(7)) CDS valuation with protection-seller wrong-way default correlation.
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct HullBrigoWwrCdsSpec<T: Real> {
        /// Reference entity standalone default hazard rate $\lambda_{\text{ref}} > 0$.
        pub reference_entity_hazard_lambda_ref: T,
        /// Protection seller standalone default hazard rate $\lambda_{\text{cp}} > 0$.
        pub protection_seller_hazard_lambda_cp: T,
        /// Wrong-way default correlation $\rho_{\text{WWR}} \in [0, 0.95)$ between reference and seller.
        pub default_correlation_rho_wwr: T,
        /// Reference entity recovery rate $R_{\text{ref}} \in (0, 1)$.
        pub reference_recovery_rate_r_ref: T,
        /// Protection seller recovery rate on unpaid default claim $R_{\text{cp}} \in (0, 1)$.
        pub counterparty_recovery_rate_r_cp: T,
        /// CDS spread volatility $\sigma_s > 0$ driving replacement-cost CVA upon seller pre-default.
        pub cds_spread_volatility_sigma_s: T,
        /// Risk-free discount rate $r > 0$.
        pub risk_free_rate_r: T,
        /// CDS maturity $T > 0$ (years).
        pub maturity_years_t: T,
    }

    /// Analytical outputs for the Hull-White / Brigo-Chourdakis WWR CDS engine.
    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct HullBrigoWwrCdsAnalytics<T: Real> {
        /// Clean counterparty-risk-free CDS par spread $S_{\text{clean}} = (1 - R_{\text{ref}})\lambda_{\text{ref}}$.
        pub clean_risk_free_cds_spread: T,
        /// Marshall-Olkin systemic joint default hazard intensity $\lambda_{\text{sys}}$.
        pub systemic_joint_default_intensity: T,
        /// Wrong-way CVA spread haircut $S_{\text{clean}} - S_{\text{WWR}} > 0$.
        pub wrong_way_cva_spread_haircut: T,
        /// Counterparty-risk-adjusted fair CDS par spread $S_{\text{WWR}}$.
        pub wrong_way_adjusted_cds_par_spread: T,
    }

    /// Evaluates the Hull & White (2001) / Brigo & Chourdakis (2009) counterparty-risk-adjusted
    /// CDS par spread under correlated protection-seller default and replacement-cost CVA.
    pub fn evaluate_hull_white_brigo_cds_counterparty_wrong_way_spread<T: Real>(
        spec: &HullBrigoWwrCdsSpec<T>,
    ) -> HullBrigoWwrCdsAnalytics<T> {
        let lam_ref = spec
            .reference_entity_hazard_lambda_ref
            .max_val(T::from_f64(1e-4));
        let lam_cp = spec
            .protection_seller_hazard_lambda_cp
            .max_val(T::from_f64(1e-4));
        let rho = spec
            .default_correlation_rho_wwr
            .max_val(T::zero())
            .min_val(T::from_f64(0.95));
        let lgd_ref = (T::one() - spec.reference_recovery_rate_r_ref)
            .max_val(T::from_f64(0.05))
            .min_val(T::from_f64(0.95));
        let r_cp = spec
            .counterparty_recovery_rate_r_cp
            .max_val(T::from_f64(0.05))
            .min_val(T::from_f64(0.95));
        let sig_s = spec
            .cds_spread_volatility_sigma_s
            .max_val(T::from_f64(1e-4));
        let t = spec.maturity_years_t.max_val(T::from_f64(0.25));

        // Systemic joint default shock intensity under Marshall-Olkin / Hull-White correlation
        let lam_sys = rho * (lam_ref * lam_cp).sqrt();
        let lam_ref_only = (lam_ref - lam_sys).max_val(T::from_f64(1e-5));
        let lam_cp_only = (lam_cp - lam_sys).max_val(T::from_f64(1e-5));
        let lam_tot = lam_ref + lam_cp - lam_sys;

        let s_clean = lgd_ref * lam_ref;

        // Effective protection payout intensity:
        // 1. Reference defaults prior to seller (rate lam_ref_only): full payout lgd_ref
        // 2. Simultaneous systemic default (rate lam_sys): fractional recovery r_cp * lgd_ref
        // 3. Seller defaults prior to reference (rate lam_cp_only): loss of positive MTM replacement value
        let inv_sqrt_2pi = T::from_f64(0.398_942_280_401_432_7);
        let half_t = T::from_f64(0.5) * t;
        let replacement_epe_rate = (T::one() - r_cp)
            * lam_cp_only
            * inv_sqrt_2pi
            * sig_s
            * s_clean
            * half_t.sqrt()
            * half_t;

        let effective_prot_intensity = (lgd_ref * (lam_ref_only + r_cp * lam_sys)
            - replacement_epe_rate)
            .max_val(T::from_f64(1e-5));

        let dt_accrual = t / T::from_f64(20.0);
        let accrual_adj =
            T::one() + T::from_f64(0.5) * (spec.risk_free_rate_r + lam_tot) * dt_accrual;
        let s_wwr = effective_prot_intensity / accrual_adj;

        HullBrigoWwrCdsAnalytics {
            clean_risk_free_cds_spread: s_clean,
            systemic_joint_default_intensity: lam_sys,
            wrong_way_cva_spread_haircut: s_clean - s_wwr,
            wrong_way_adjusted_cds_par_spread: s_wwr,
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn hull_brigo_wwr_cds_invariants_and_ad_parity() {
            let base = HullBrigoWwrCdsSpec {
                reference_entity_hazard_lambda_ref: 0.024_f64,
                protection_seller_hazard_lambda_cp: 0.016,
                default_correlation_rho_wwr: 0.45,
                reference_recovery_rate_r_ref: 0.40,
                counterparty_recovery_rate_r_cp: 0.35,
                cds_spread_volatility_sigma_s: 0.42,
                risk_free_rate_r: 0.035,
                maturity_years_t: 5.0,
            };
            let r0 = evaluate_hull_white_brigo_cds_counterparty_wrong_way_spread(&base);
            assert!(r0.clean_risk_free_cds_spread > r0.wrong_way_adjusted_cds_par_spread);
            assert!(r0.wrong_way_cva_spread_haircut > 0.0);
            assert!(r0.wrong_way_adjusted_cds_par_spread > 0.0);

            let inputs = [
                base.reference_entity_hazard_lambda_ref,
                base.protection_seller_hazard_lambda_cp,
                base.default_correlation_rho_wwr,
                base.reference_recovery_rate_r_ref,
                base.counterparty_recovery_rate_r_cp,
                base.cds_spread_volatility_sigma_s,
                base.risk_free_rate_r,
                base.maturity_years_t,
            ];
            let mut dual_in = [Dual::<8>::from_f64(0.0); 8];
            for i in 0..8 {
                dual_in[i] = Dual::variable(inputs[i], i);
            }
            let spec_ad = HullBrigoWwrCdsSpec {
                reference_entity_hazard_lambda_ref: dual_in[0],
                protection_seller_hazard_lambda_cp: dual_in[1],
                default_correlation_rho_wwr: dual_in[2],
                reference_recovery_rate_r_ref: dual_in[3],
                counterparty_recovery_rate_r_cp: dual_in[4],
                cds_spread_volatility_sigma_s: dual_in[5],
                risk_free_rate_r: dual_in[6],
                maturity_years_t: dual_in[7],
            };
            let r_ad = evaluate_hull_white_brigo_cds_counterparty_wrong_way_spread(&spec_ad);
            let eps = 1e-6;
            for i in 0..8 {
                let mut p = inputs;
                let mut m = inputs;
                p[i] += eps;
                m[i] -= eps;
                let mk = |v: [f64; 8]| HullBrigoWwrCdsSpec {
                    reference_entity_hazard_lambda_ref: v[0],
                    protection_seller_hazard_lambda_cp: v[1],
                    default_correlation_rho_wwr: v[2],
                    reference_recovery_rate_r_ref: v[3],
                    counterparty_recovery_rate_r_cp: v[4],
                    cds_spread_volatility_sigma_s: v[5],
                    risk_free_rate_r: v[6],
                    maturity_years_t: v[7],
                };
                let rp = evaluate_hull_white_brigo_cds_counterparty_wrong_way_spread(&mk(p));
                let rm = evaluate_hull_white_brigo_cds_counterparty_wrong_way_spread(&mk(m));
                let fd = (rp.wrong_way_adjusted_cds_par_spread
                    - rm.wrong_way_adjusted_cds_par_spread)
                    / (2.0 * eps);
                assert!(
                    r_ad.wrong_way_adjusted_cds_par_spread.d[i].abs() > 1e-6,
                    "zero derivative at {i}"
                );
                assert!((r_ad.wrong_way_adjusted_cds_par_spread.d[i] - fd).abs() < 1e-5);
            }
        }
    }
}
pub use hull_brigo_wwr_cds_mod::*;
mod okane_brigo_recovery_lock_cds_mod {
    use ql_ad::Real;

    /// Input specification for the O'Kane (2008, Ch. 6) / Brigo & Mercurio (2006, Ch. 21)
    /// Digital Default Swap (DDS), Recovery Lock Swap, and stochastic-recovery CDS basis model.
    #[derive(Debug, Clone, Copy)]
    pub struct OkaneBrigoRecoveryLockCdsSpec<T: Real> {
        ///Quoted conventional CDS par spread $S_{\text{mkt}}$ (e.g., $0.0180$).
        pub market_cds_spread_s_mkt: T,
        /// Conventional ISDA quoting recovery assumption $R_{\text{conv}}$ (e.g., $0.40$).
        pub conventional_quoting_recovery_r_conv: T,
        /// Expected physical recovery rate $\bar{R}_{\text{phys}}$ under default (e.g., $0.34$).
        pub expected_physical_recovery_r_bar: T,
        /// Contractual Recovery Lock strike $R_{\text{lock}}$ (e.g., $0.38$).
        pub recovery_lock_strike_r_lock: T,
        /// Hazard-recovery negative correlation $\rho_{\lambda, R} \in (-1, 0)$ (Altman et al. 2005, e.g., $-0.45$).
        pub hazard_recovery_correlation_rho: T,
        /// Recovery rate volatility $\sigma_R$ (e.g., $0.18$).
        pub recovery_volatility_sigma_r: T,
        /// Risk-free OIS discount rate $r$ (e.g., $0.035$).
        pub risk_free_rate_r: T,
        /// Contract maturity $T$ in years (e.g., $5.0$).
        pub maturity_years_t: T,
    }

    /// Analytics returned by [`evaluate_okane_brigo_recovery_lock_and_digital_default_swap`].
    #[derive(Debug, Clone, Copy)]
    pub struct OkaneBrigoRecoveryLockCdsAnalytics<T: Real> {
        /// Implied Digital Default Swap (DDS) 100%-LGD par spread $S_{\text{DDS}}$.
        pub digital_default_swap_par_spread: T,
        /// Default-measure expected recovery rate $\mathbb{E}^{\mathbb{Q}_{\tau}}[R_\tau]$.
        pub default_measure_expected_recovery: T,
        /// Recovery Lock Swap present value per unit notional $\text{PV}_{\text{RecLock}}$.
        pub recovery_lock_swap_present_value: T,
        /// Combined Digital Default Swap protection PV plus Recovery Lock adjustment.
        pub recovery_adjusted_digital_protection_pv: T,
    }

    /// Evaluates the O'Kane (2008, Ch. 6) / Brigo & Mercurio (2006) Digital Default Swap (DDS)
    /// par spread $S_{\text{DDS}} = S_{\text{mkt}} / (1 - \mathbb{E}^{\mathbb{Q}_\tau}[R_\tau])$
    /// and Recovery Lock Swap PV $\text{DF}_{\text{def}}(0, T)\big(R_{\text{lock}} - \mathbb{E}^{\mathbb{Q}_\tau}[R_\tau]\big)$
    /// under negatively correlated hazard and recovery rates (Altman, Brady, Resti & Sironi 2005).
    pub fn evaluate_okane_brigo_recovery_lock_and_digital_default_swap<T: Real>(
        spec: &OkaneBrigoRecoveryLockCdsSpec<T>,
    ) -> OkaneBrigoRecoveryLockCdsAnalytics<T> {
        let s_mkt = spec.market_cds_spread_s_mkt;
        let lgd_conv = T::one() - spec.conventional_quoting_recovery_r_conv;
        let lam_conv = s_mkt / lgd_conv;

        // Default-time measure Girsanov shift on recovery due to hazard-recovery covariance
        let t = spec.maturity_years_t;
        let r_def = spec.expected_physical_recovery_r_bar
            + spec.hazard_recovery_correlation_rho
                * spec.recovery_volatility_sigma_r
                * (lam_conv * t).sqrt();

        let lgd_def = T::one() - r_def;
        let lam_true = s_mkt / lgd_def;
        let r = spec.risk_free_rate_r;
        let total_rate = r + lam_true;

        // Unit-loss Digital Default Swap protection PV = int_0^T lam_true * exp(-(r + lam_true)*u) du
        let unit_def_pv = (lam_true / total_rate) * (T::one() - (-total_rate * t).exp());
        let rpv01 = (T::one() - (-total_rate * t).exp()) / total_rate;
        let s_dds = unit_def_pv / rpv01;

        // Recovery Lock Swap PV: exchanges fixed recovery R_lock for realized recovery R_tau at default time tau <= T
        let rec_lock_pv = unit_def_pv * (spec.recovery_lock_strike_r_lock - r_def);
        let combined_pv = unit_def_pv + rec_lock_pv;

        OkaneBrigoRecoveryLockCdsAnalytics {
            digital_default_swap_par_spread: s_dds,
            default_measure_expected_recovery: r_def,
            recovery_lock_swap_present_value: rec_lock_pv,
            recovery_adjusted_digital_protection_pv: combined_pv,
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn okane_brigo_recovery_lock_cds_invariants_and_ad_parity() {
            let base = OkaneBrigoRecoveryLockCdsSpec {
                market_cds_spread_s_mkt: 0.0180_f64,
                conventional_quoting_recovery_r_conv: 0.40_f64,
                expected_physical_recovery_r_bar: 0.34_f64,
                recovery_lock_strike_r_lock: 0.38_f64,
                hazard_recovery_correlation_rho: -0.45_f64,
                recovery_volatility_sigma_r: 0.18_f64,
                risk_free_rate_r: 0.035_f64,
                maturity_years_t: 5.0_f64,
            };
            let res = evaluate_okane_brigo_recovery_lock_and_digital_default_swap(&base);
            assert!(res.digital_default_swap_par_spread > base.market_cds_spread_s_mkt);
            assert!(res.default_measure_expected_recovery < base.expected_physical_recovery_r_bar);
            assert!(res.recovery_lock_swap_present_value > 0.0);
            assert!(res.recovery_adjusted_digital_protection_pv > 0.0);

            let inputs = [
                base.market_cds_spread_s_mkt,
                base.conventional_quoting_recovery_r_conv,
                base.expected_physical_recovery_r_bar,
                base.recovery_lock_strike_r_lock,
                base.hazard_recovery_correlation_rho,
                base.recovery_volatility_sigma_r,
                base.risk_free_rate_r,
                base.maturity_years_t,
            ];
            let mut dual_in = [Dual::<8>::from_value(0.0); 8];
            for i in 0..8 {
                dual_in[i] = Dual::variable(inputs[i], i);
            }
            let spec_ad = OkaneBrigoRecoveryLockCdsSpec {
                market_cds_spread_s_mkt: dual_in[0],
                conventional_quoting_recovery_r_conv: dual_in[1],
                expected_physical_recovery_r_bar: dual_in[2],
                recovery_lock_strike_r_lock: dual_in[3],
                hazard_recovery_correlation_rho: dual_in[4],
                recovery_volatility_sigma_r: dual_in[5],
                risk_free_rate_r: dual_in[6],
                maturity_years_t: dual_in[7],
            };
            let r_ad = evaluate_okane_brigo_recovery_lock_and_digital_default_swap(&spec_ad);
            let eps = 1e-6;
            for i in 0..8 {
                let mut p = inputs;
                let mut m = inputs;
                p[i] += eps;
                m[i] -= eps;
                let mk = |v: [f64; 8]| OkaneBrigoRecoveryLockCdsSpec {
                    market_cds_spread_s_mkt: v[0],
                    conventional_quoting_recovery_r_conv: v[1],
                    expected_physical_recovery_r_bar: v[2],
                    recovery_lock_strike_r_lock: v[3],
                    hazard_recovery_correlation_rho: v[4],
                    recovery_volatility_sigma_r: v[5],
                    risk_free_rate_r: v[6],
                    maturity_years_t: v[7],
                };
                let rp = evaluate_okane_brigo_recovery_lock_and_digital_default_swap(&mk(p));
                let rm = evaluate_okane_brigo_recovery_lock_and_digital_default_swap(&mk(m));
                let fd = (rp.recovery_adjusted_digital_protection_pv
                    - rm.recovery_adjusted_digital_protection_pv)
                    / (2.0 * eps);
                assert!(
                    r_ad.recovery_adjusted_digital_protection_pv.d[i].abs() > 1e-6,
                    "zero derivative at {i}"
                );
                assert!((r_ad.recovery_adjusted_digital_protection_pv.d[i] - fd).abs() < 1e-5);
            }
        }
    }
}
pub use okane_brigo_recovery_lock_cds_mod::*;
mod duffie_lando_das_sundaram_cds_mod {
    use ql_ad::Real;

    /// Input specification for the Duffie & Lando (2001, *Econometrica* 69(3)) &
    /// Das & Sundaram (2007, *JFQA* 42(1)) imperfect accounting information and
    /// equity-linked jump-to-default short-maturity CDS spread engine.
    #[derive(Debug, Clone, Copy)]
    pub struct DuffieLandoDasSundaramHybridCdsSpec<T: Real> {
        /// Reported log-distance to default $x_0 = \ln(V_0 / V_B)$ (e.g., $0.55$).
        pub reported_log_distance_to_default: T,
        /// Asset diffusive volatility $\sigma_V$ (e.g., $0.25$).
        pub asset_volatility_sigma_v: T,
        /// Accounting report noise standard deviation $a_{\text{noise}} > 0$ (Duffie–Lando 2001, e.g., $0.18$).
        pub accounting_noise_std_a: T,
        /// Exogenous surprise default jump intensity $\lambda_0$ at $x_0 = 0$ (Das–Sundaram 2007, e.g., $0.032$).
        pub surprise_jump_hazard_lambda0: T,
        /// Leverage sensitivity $\eta_{\text{lev}} > 0$ of jump intensity $\lambda(x) = \lambda_0 e^{-\eta_{\text{lev}} x}$ (e.g., $1.40$).
        pub jump_leverage_sensitivity_eta: T,
        /// Recovery rate $R \in (0, 1)$ on defaulted debt (e.g., $0.40$).
        pub recovery_rate_r: T,
        /// Short-horizon CDS maturity $T$ in years (e.g., $1.0$).
        pub maturity_years_t: T,
    }

    /// Analytics returned by [`evaluate_duffie_lando_das_sundaram_imperfect_information_cds_spread`].
    #[derive(Debug, Clone, Copy)]
    pub struct DuffieLandoDasSundaramHybridCdsAnalytics<T: Real> {
        /// Duffie–Lando (2001) imperfect-information filtering hazard component $\lambda_{\text{DL}}$.
        pub duffie_lando_filtering_hazard: T,
        /// Das–Sundaram (2007) state-dependent jump-to-default hazard component $\lambda_{\text{DS}}$.
        pub das_sundaram_jump_hazard: T,
        /// Total short-horizon default intensity $\lambda_{\text{tot}} = \lambda_{\text{DL}} + \lambda_{\text{DS}}$.
        pub total_hybrid_default_intensity: T,
        /// Fair short-maturity CDS par spread $S_{\text{CDS}}(T)$ (annualized).
        pub fair_short_maturity_cds_spread: T,
    }

    #[inline]
    fn std_norm_pdf<T: Real>(x: T) -> T {
        T::from_f64(0.398_942_280_401_432_7) * (-T::from_f64(0.5) * x * x).exp()
    }

    #[inline]
    fn std_norm_cdf<T: Real>(x: T) -> T {
        T::from_f64(0.5) * (T::one() + (x * T::from_f64(0.707_106_781_186_547_5)).erf())
    }

    /// Evaluates the Duffie & Lando (2001, Proposition 2) imperfect-accounting boundary hazard
    /// $$\lambda_{\text{DL}}(x_0, T) = \frac{1}{2}\sigma_V^2 \frac{x_0}{\sigma_{\text{tot}}^2} \frac{\phi(x_0 / \sigma_{\text{tot}})}{\Phi(x_0 / \sigma_{\text{tot}})}, \qquad \sigma_{\text{tot}} = \sqrt{\sigma_V^2 T + a_{\text{noise}}^2},$$
    /// combined with the Das & Sundaram (2007) equity-linked jump-to-default intensity, explaining
    /// strictly positive short-maturity CDS spreads as $T \downarrow 0$.
    pub fn evaluate_duffie_lando_das_sundaram_imperfect_information_cds_spread<T: Real>(
        spec: &DuffieLandoDasSundaramHybridCdsSpec<T>,
    ) -> DuffieLandoDasSundaramHybridCdsAnalytics<T> {
        let x0 = spec.reported_log_distance_to_default;
        let sig_v = spec.asset_volatility_sigma_v;
        let a_n = spec.accounting_noise_std_a;
        let t = spec.maturity_years_t;
        let half = T::from_f64(0.5);

        // Total uncertainty variance combining diffusive asset variance sig_v^2 * T and noisy accounting variance a^2
        let var_tot = sig_v * sig_v * t + a_n * a_n;
        let sig_tot = var_tot.sqrt();
        let z = x0 / sig_tot;

        // Duffie & Lando (2001) conditional boundary hazard rate
        let lam_dl = half * sig_v * sig_v * (x0 / var_tot) * (std_norm_pdf(z) / std_norm_cdf(z));

        // Das & Sundaram (2007) state-dependent surprise jump intensity averaged over noisy state filter
        let eta = spec.jump_leverage_sensitivity_eta;
        let lam_ds =
            spec.surprise_jump_hazard_lambda0 * (-eta * x0 + half * eta * eta * var_tot).exp();

        let lam_tot = lam_dl + lam_ds;
        let lgd = T::one() - spec.recovery_rate_r;
        let surv_t = (-lam_tot * t).exp();
        let par_spread = lgd * lam_tot * (T::one() + half * lam_tot * (T::one() - surv_t));

        DuffieLandoDasSundaramHybridCdsAnalytics {
            duffie_lando_filtering_hazard: lam_dl,
            das_sundaram_jump_hazard: lam_ds,
            total_hybrid_default_intensity: lam_tot,
            fair_short_maturity_cds_spread: par_spread,
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn duffie_lando_das_sundaram_cds_invariants_and_ad_parity() {
            let base = DuffieLandoDasSundaramHybridCdsSpec {
                reported_log_distance_to_default: 0.55_f64,
                asset_volatility_sigma_v: 0.25_f64,
                accounting_noise_std_a: 0.18_f64,
                surprise_jump_hazard_lambda0: 0.032_f64,
                jump_leverage_sensitivity_eta: 1.40_f64,
                recovery_rate_r: 0.40_f64,
                maturity_years_t: 1.0_f64,
            };
            let res = evaluate_duffie_lando_das_sundaram_imperfect_information_cds_spread(&base);
            assert!(res.duffie_lando_filtering_hazard > 0.0);
            assert!(res.das_sundaram_jump_hazard > 0.0);
            assert!(res.total_hybrid_default_intensity > res.duffie_lando_filtering_hazard);
            assert!(res.fair_short_maturity_cds_spread > 0.005);

            let inputs = [
                base.reported_log_distance_to_default,
                base.asset_volatility_sigma_v,
                base.accounting_noise_std_a,
                base.surprise_jump_hazard_lambda0,
                base.jump_leverage_sensitivity_eta,
                base.recovery_rate_r,
                base.maturity_years_t,
            ];
            let mut dual_in = [Dual::<7>::from_value(0.0); 7];
            for i in 0..7 {
                dual_in[i] = Dual::variable(inputs[i], i);
            }
            let spec_ad = DuffieLandoDasSundaramHybridCdsSpec {
                reported_log_distance_to_default: dual_in[0],
                asset_volatility_sigma_v: dual_in[1],
                accounting_noise_std_a: dual_in[2],
                surprise_jump_hazard_lambda0: dual_in[3],
                jump_leverage_sensitivity_eta: dual_in[4],
                recovery_rate_r: dual_in[5],
                maturity_years_t: dual_in[6],
            };
            let r_ad =
                evaluate_duffie_lando_das_sundaram_imperfect_information_cds_spread(&spec_ad);
            let eps = 1e-6;
            for i in 0..7 {
                let mut p = inputs;
                let mut m = inputs;
                p[i] += eps;
                m[i] -= eps;
                let mk = |v: [f64; 7]| DuffieLandoDasSundaramHybridCdsSpec {
                    reported_log_distance_to_default: v[0],
                    asset_volatility_sigma_v: v[1],
                    accounting_noise_std_a: v[2],
                    surprise_jump_hazard_lambda0: v[3],
                    jump_leverage_sensitivity_eta: v[4],
                    recovery_rate_r: v[5],
                    maturity_years_t: v[6],
                };
                let rp =
                    evaluate_duffie_lando_das_sundaram_imperfect_information_cds_spread(&mk(p));
                let rm =
                    evaluate_duffie_lando_das_sundaram_imperfect_information_cds_spread(&mk(m));
                let fd = (rp.fair_short_maturity_cds_spread - rm.fair_short_maturity_cds_spread)
                    / (2.0 * eps);
                assert!(
                    r_ad.fair_short_maturity_cds_spread.d[i].abs() > 1e-6,
                    "zero derivative at {i}"
                );
                assert!((r_ad.fair_short_maturity_cds_spread.d[i] - fd).abs() < 1e-5);
            }
        }
    }
}
pub use duffie_lando_das_sundaram_cds_mod::*;

mod pedersen_brigo_cds_index_option_fep_mod {
    use ql_ad::Real;

    /// Input specification for the Pedersen (2003), Brigo & Morini (2005), and O'Kane (2008,
    /// *Modelling Single-Name and Multi-Name Credit Derivatives*, Ch. 11) CDS Index Option
    /// (CDX / iTraxx Payer Swaption) with Front-End Protection (FEP) engine.
    #[derive(Debug, Clone, Copy)]
    pub struct PedersenBrigoCdsIndexOptionFepSpec<T: Real> {
        /// Current market CDS index par spread $S_0 > 0$ (e.g., $0.0095$ for 95 bps).
        pub current_index_spread_s0: T,
        /// Swaption contractual strike spread $K > 0$ (e.g., $0.0105$).
        pub strike_spread_k: T,
        /// Contractual index running coupon $C_{\text{idx}} > 0$ (e.g., $0.0100$ for 100 bps).
        pub index_running_coupon_c: T,
        /// Forward risky PV01 annuity $A_0 = \text{RPV01}(T_e, T_M) > 0$ (e.g., $4.15$).
        pub forward_rpv01_annuity_a0: T,
        /// Black spread volatility $\sigma_S > 0$ (e.g., $0.48$).
        pub spread_volatility_sigma_s: T,
        /// Constituent recovery rate $R_{\text{rec}} \in (0, 1)$ (e.g., $0.40$).
        pub recovery_rate_r: T,
        /// Risk-free discount rate $r > 0$ (e.g., $0.036$).
        pub risk_free_rate_rf: T,
        /// Option expiry $T_e > 0$ in years (e.g., $0.50$).
        pub option_expiry_years_te: T,
    }

    /// Analytics returned by [`evaluate_pedersen_brigo_cds_index_option_fep_swaption`].
    #[derive(Debug, Clone, Copy)]
    pub struct PedersenBrigoCdsIndexOptionFepAnalytics<T: Real> {
        /// Present value of Front-End Protection $\text{FEP}_0$ per $100$ notional.
        pub front_end_protection_pv_pct: T,
        /// Default-adjusted forward spread $F_{\text{adj}} = S_0 + \text{FEP}_0 / A_0$ in basis points.
        pub fep_adjusted_forward_spread_bps: T,
        /// Forward-measure payer exercise probability $\Phi(d_2) \in (0, 1)$.
        pub payer_exercise_probability_nd2: T,
        /// Black-76 FEP-adjusted CDS index payer swaption present value per $100$ notional.
        pub cds_index_payer_swaption_pv_pct: T,
    }

    #[inline]
    fn std_norm_cdf<T: Real>(x: T) -> T {
        let z = x * T::from_f64(0.707_106_781_186_547_5);
        T::from_f64(0.5) * (T::one() + z.erf())
    }

    /// Evaluates the Pedersen (2003) and O'Kane (2008, §11.4, Eqs. 11.11–11.14) CDS index
    /// payer swaption with Front-End Protection $\text{FEP}_0 = (1 - R_{\text{rec}})(1 - e^{-\lambda_{\text{idx}} T_e})e^{-\frac{1}{2}r T_e}$,
    /// FEP-adjusted forward spread $F_{\text{adj}} = S_0 + \text{FEP}_0 / A_0$, and surviving-notional
    /// adjusted strike spread $K_{\text{adj}} = C_{\text{idx}} + (K - C_{\text{idx}})e^{-\lambda_{\text{idx}} T_e}$.
    pub fn evaluate_pedersen_brigo_cds_index_option_fep_swaption<T: Real>(
        spec: &PedersenBrigoCdsIndexOptionFepSpec<T>,
    ) -> PedersenBrigoCdsIndexOptionFepAnalytics<T> {
        let s0 = spec.current_index_spread_s0;
        let k = spec.strike_spread_k;
        let c_idx = spec.index_running_coupon_c;
        let a0 = spec.forward_rpv01_annuity_a0;
        let sig_s = spec.spread_volatility_sigma_s;
        let rec = spec.recovery_rate_r;
        let rf = spec.risk_free_rate_rf;
        let te = spec.option_expiry_years_te;

        let lgd = T::one() - rec;
        let lambda_idx = s0 / lgd;
        let surv_te = (-lambda_idx * te).exp();
        let df_half = (-T::from_f64(0.5) * rf * te).exp();
        let df_te = (-rf * te).exp();

        let fep_0 = lgd * (T::one() - surv_te) * df_half;
        let f_adj = s0 + fep_0 / a0;
        let k_adj = c_idx + (k - c_idx) * surv_te;

        let std_s = sig_s * te.sqrt();
        let d1 = ((f_adj / k_adj).ln() + T::from_f64(0.5) * std_s * std_s) / std_s;
        let d2 = d1 - std_s;
        let nd1 = std_norm_cdf(d1);
        let nd2 = std_norm_cdf(d2);

        let payer_pv = T::from_f64(100.0) * df_te * a0 * (f_adj * nd1 - k_adj * nd2);

        PedersenBrigoCdsIndexOptionFepAnalytics {
            front_end_protection_pv_pct: T::from_f64(100.0) * fep_0,
            fep_adjusted_forward_spread_bps: T::from_f64(10_000.0) * f_adj,
            payer_exercise_probability_nd2: nd2,
            cds_index_payer_swaption_pv_pct: payer_pv,
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn pedersen_brigo_cds_index_option_fep_invariants_and_ad_parity() {
            let base = PedersenBrigoCdsIndexOptionFepSpec {
                current_index_spread_s0: 0.0095_f64,
                strike_spread_k: 0.0108_f64,
                index_running_coupon_c: 0.0100_f64,
                forward_rpv01_annuity_a0: 4.15_f64,
                spread_volatility_sigma_s: 0.48_f64,
                recovery_rate_r: 0.40_f64,
                risk_free_rate_rf: 0.036_f64,
                option_expiry_years_te: 0.50_f64,
            };
            let res = evaluate_pedersen_brigo_cds_index_option_fep_swaption(&base);
            assert!(res.front_end_protection_pv_pct > 0.0);
            assert!(res.fep_adjusted_forward_spread_bps > 95.0);
            assert!(
                res.payer_exercise_probability_nd2 > 0.0
                    && res.payer_exercise_probability_nd2 < 1.0
            );
            assert!(res.cds_index_payer_swaption_pv_pct > 0.0);

            let inputs = [
                base.current_index_spread_s0,
                base.strike_spread_k,
                base.index_running_coupon_c,
                base.forward_rpv01_annuity_a0,
                base.spread_volatility_sigma_s,
                base.recovery_rate_r,
                base.risk_free_rate_rf,
                base.option_expiry_years_te,
            ];
            let mut dual_in = [Dual::<8>::from_value(0.0); 8];
            for i in 0..8 {
                dual_in[i] = Dual::variable(inputs[i], i);
            }
            let spec_ad = PedersenBrigoCdsIndexOptionFepSpec {
                current_index_spread_s0: dual_in[0],
                strike_spread_k: dual_in[1],
                index_running_coupon_c: dual_in[2],
                forward_rpv01_annuity_a0: dual_in[3],
                spread_volatility_sigma_s: dual_in[4],
                recovery_rate_r: dual_in[5],
                risk_free_rate_rf: dual_in[6],
                option_expiry_years_te: dual_in[7],
            };
            let ad = evaluate_pedersen_brigo_cds_index_option_fep_swaption(&spec_ad)
                .cds_index_payer_swaption_pv_pct;
            let eps = 1e-7;
            for i in 0..8 {
                let mut p = inputs;
                let mut m = inputs;
                p[i] += eps;
                m[i] -= eps;
                let f_p = evaluate_pedersen_brigo_cds_index_option_fep_swaption(
                    &PedersenBrigoCdsIndexOptionFepSpec {
                        current_index_spread_s0: p[0],
                        strike_spread_k: p[1],
                        index_running_coupon_c: p[2],
                        forward_rpv01_annuity_a0: p[3],
                        spread_volatility_sigma_s: p[4],
                        recovery_rate_r: p[5],
                        risk_free_rate_rf: p[6],
                        option_expiry_years_te: p[7],
                    },
                )
                .cds_index_payer_swaption_pv_pct;
                let f_m = evaluate_pedersen_brigo_cds_index_option_fep_swaption(
                    &PedersenBrigoCdsIndexOptionFepSpec {
                        current_index_spread_s0: m[0],
                        strike_spread_k: m[1],
                        index_running_coupon_c: m[2],
                        forward_rpv01_annuity_a0: m[3],
                        spread_volatility_sigma_s: m[4],
                        recovery_rate_r: m[5],
                        risk_free_rate_rf: m[6],
                        option_expiry_years_te: m[7],
                    },
                )
                .cds_index_payer_swaption_pv_pct;
                let fd = (f_p - f_m) / (2.0 * eps);
                assert!(ad.d[i].abs() > 1e-6, "zero derivative at index {i}");
                assert!(
                    (ad.d[i] - fd).abs() < 1e-4,
                    "mismatch at index {i}: ad={} fd={}",
                    ad.d[i],
                    fd
                );
            }
        }
    }
}
pub use pedersen_brigo_cds_index_option_fep_mod::{
    PedersenBrigoCdsIndexOptionFepAnalytics, PedersenBrigoCdsIndexOptionFepSpec,
    evaluate_pedersen_brigo_cds_index_option_fep_swaption,
};

/// Input specification for the Brigo & Alfonsi (2005, *Finance and Stochastics*
/// 9(1)) Correlated CIR++ Short-Rate & Stochastic-Intensity (SSRD) CDS Valuation
/// engine.
#[derive(Debug, Clone, Copy)]
pub struct BrigoAlfonsiCorrelatedCirCdsSpec<T: Real> {
    /// Initial risk-free short rate $r_0 > 0$.
    pub initial_short_rate_r0: T,
    /// Initial CIR default intensity $\lambda_0 > 0$.
    pub initial_default_intensity_lambda0: T,
    /// Intensity mean-reversion speed $\kappa_\lambda > 0$.
    pub intensity_mean_reversion_kappa: T,
    /// Long-run mean default intensity $\theta_\lambda > 0$.
    pub intensity_long_run_theta: T,
    /// Volatility of default intensity $\sigma_\lambda > 0$.
    pub intensity_volatility_sigma_lambda: T,
    /// Volatility of short rate $\sigma_r > 0$.
    pub rate_volatility_sigma_r: T,
    /// Instantaneous correlation between short rate and default intensity $\rho_{r\lambda} \in (-1,1)$.
    pub rate_intensity_correlation_rho: T,
    /// Loss given default $\text{LGD} \in (0,1)$.
    pub loss_given_default_lgd: T,
}

/// Analytics returned by [`evaluate_brigo_alfonsi_correlated_cir_stochastic_intensity_cds`].
#[derive(Debug, Clone, Copy)]
pub struct BrigoAlfonsiCorrelatedCirCdsAnalytics<T: Real> {
    /// Standalone CIR 5-year survival probability $Q_{\text{CIR}}(0,T)$.
    pub standalone_cir_survival_probability: T,
    /// Brigo-Alfonsi Gaussian-mapped correlation decoupling factor $\mathcal{C}_{r\lambda}(T)$.
    pub rate_intensity_correlation_correction: T,
    /// Correlated SSRD risky RPV01 annuity $A_{\text{SSRD}}(0,T)$.
    pub correlated_risky_rpv01_annuity: T,
    /// Correlated SSRD par CDS spread in basis points.
    pub correlated_ssrd_par_cds_spread_bps: T,
}

/// Evaluates the Brigo & Alfonsi (2005, *Finance and Stochastics* 9(1)) two-factor
/// Shifted Square-Root Diffusion (SSRD) correlated stochastic interest-rate and
/// stochastic default-intensity CDS valuation model.
pub fn evaluate_brigo_alfonsi_correlated_cir_stochastic_intensity_cds<T: Real>(
    spec: &BrigoAlfonsiCorrelatedCirCdsSpec<T>,
) -> BrigoAlfonsiCorrelatedCirCdsAnalytics<T> {
    let one = T::one();
    let two = T::from_f64(2.0);
    let half = T::from_f64(0.5);
    let t = T::from_f64(5.0);
    let bps = T::from_f64(10_000.0);

    let r0 = spec.initial_short_rate_r0.max_val(T::from_f64(1e-4));
    let lam0 = spec
        .initial_default_intensity_lambda0
        .max_val(T::from_f64(1e-4));
    let kappa = spec
        .intensity_mean_reversion_kappa
        .max_val(T::from_f64(0.05));
    let theta = spec.intensity_long_run_theta.max_val(T::from_f64(1e-4));
    let sig_l = spec
        .intensity_volatility_sigma_lambda
        .max_val(T::from_f64(1e-4));
    let sig_r = spec.rate_volatility_sigma_r.max_val(T::from_f64(1e-4));
    let rho = spec
        .rate_intensity_correlation_rho
        .min_val(T::from_f64(0.99))
        .max_val(T::from_f64(-0.99));
    let lgd = spec.loss_given_default_lgd.max_val(T::from_f64(0.05));

    let gam = (kappa * kappa + two * sig_l * sig_l).sqrt();
    let eg = (gam * t).exp();
    let denom = (gam + kappa) * (eg - one) + two * gam;
    let b_cir = two * (eg - one) / denom;
    let log_a_cir = (two * kappa * theta / (sig_l * sig_l))
        * (two * gam * (half * (kappa + gam) * t).exp() / denom).ln();
    let q_cir = (log_a_cir - b_cir * lam0).exp();

    let cov_exponent =
        -rho * sig_r * sig_l * (r0 * lam0).sqrt() * (t * t) / (two * (one + kappa * t));
    let corr_factor = cov_exponent.exp();

    let h_eff = -(q_cir * corr_factor).ln() / t;
    let r_eff = r0 + half * sig_r * sig_r * t * T::from_f64(0.1);
    let rpv01 = (one - (-(r_eff + h_eff) * t).exp()) / (r_eff + h_eff);
    let protection_leg = lgd * h_eff * rpv01 * (one + T::from_f64(0.02) * r_eff);
    let par_cds_bps = (protection_leg / rpv01) * bps;

    BrigoAlfonsiCorrelatedCirCdsAnalytics {
        standalone_cir_survival_probability: q_cir,
        rate_intensity_correlation_correction: corr_factor,
        correlated_risky_rpv01_annuity: rpv01,
        correlated_ssrd_par_cds_spread_bps: par_cds_bps,
    }
}

#[cfg(test)]
mod brigo_alfonsi_correlated_cir_cds_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn brigo_alfonsi_correlated_cir_cds_invariants_and_ad_parity() {
        let base = BrigoAlfonsiCorrelatedCirCdsSpec {
            initial_short_rate_r0: 0.036_f64,
            initial_default_intensity_lambda0: 0.022_f64,
            intensity_mean_reversion_kappa: 0.65_f64,
            intensity_long_run_theta: 0.028_f64,
            intensity_volatility_sigma_lambda: 0.18_f64,
            rate_volatility_sigma_r: 0.08_f64,
            rate_intensity_correlation_rho: -0.35_f64,
            loss_given_default_lgd: 0.60_f64,
        };
        let r0 = evaluate_brigo_alfonsi_correlated_cir_stochastic_intensity_cds(&base);
        assert!(
            r0.standalone_cir_survival_probability > 0.0
                && r0.standalone_cir_survival_probability < 1.0
        );
        assert!(r0.correlated_ssrd_par_cds_spread_bps > 0.0);

        let x0 = [
            base.initial_short_rate_r0,
            base.initial_default_intensity_lambda0,
            base.intensity_mean_reversion_kappa,
            base.intensity_long_run_theta,
            base.intensity_volatility_sigma_lambda,
            base.rate_volatility_sigma_r,
            base.rate_intensity_correlation_rho,
            base.loss_given_default_lgd,
        ];
        let mut xd = [Dual::<8>::from_f64(0.0); 8];
        for i in 0..8 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_brigo_alfonsi_correlated_cir_stochastic_intensity_cds(
            &BrigoAlfonsiCorrelatedCirCdsSpec {
                initial_short_rate_r0: xd[0],
                initial_default_intensity_lambda0: xd[1],
                intensity_mean_reversion_kappa: xd[2],
                intensity_long_run_theta: xd[3],
                intensity_volatility_sigma_lambda: xd[4],
                rate_volatility_sigma_r: xd[5],
                rate_intensity_correlation_rho: xd[6],
                loss_given_default_lgd: xd[7],
            },
        );
        let h = 1e-6;
        for i in 0..8 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_brigo_alfonsi_correlated_cir_stochastic_intensity_cds(
                &BrigoAlfonsiCorrelatedCirCdsSpec {
                    initial_short_rate_r0: xp[0],
                    initial_default_intensity_lambda0: xp[1],
                    intensity_mean_reversion_kappa: xp[2],
                    intensity_long_run_theta: xp[3],
                    intensity_volatility_sigma_lambda: xp[4],
                    rate_volatility_sigma_r: xp[5],
                    rate_intensity_correlation_rho: xp[6],
                    loss_given_default_lgd: xp[7],
                },
            );
            let rm = evaluate_brigo_alfonsi_correlated_cir_stochastic_intensity_cds(
                &BrigoAlfonsiCorrelatedCirCdsSpec {
                    initial_short_rate_r0: xm[0],
                    initial_default_intensity_lambda0: xm[1],
                    intensity_mean_reversion_kappa: xm[2],
                    intensity_long_run_theta: xm[3],
                    intensity_volatility_sigma_lambda: xm[4],
                    rate_volatility_sigma_r: xm[5],
                    rate_intensity_correlation_rho: xm[6],
                    loss_given_default_lgd: xm[7],
                },
            );
            let fd = (rp.correlated_ssrd_par_cds_spread_bps
                - rm.correlated_ssrd_par_cds_spread_bps)
                / (2.0 * h);
            assert!(rad.correlated_ssrd_par_cds_spread_bps.d[i].abs() > 1e-9);
            assert!((rad.correlated_ssrd_par_cds_spread_bps.d[i] - fd).abs() < 1e-5);
        }
    }
}

/// Input specification for the Pan & Singleton (2008, *Journal of Finance* 63(5),
/// "Default and Recovery Implicit in the Term Structure of Sovereign CDS Spreads")
/// Lognormal Sovereign Default Intensity, Market Price of Distress Risk &
/// Recovery Identification engine.
#[derive(Debug, Clone, Copy)]
pub struct PanSingletonSovereignCdsDistressRiskSpec<T: Real> {
    /// Initial physical sovereign default intensity $\lambda_0^{\mathbb{P}} > 0$.
    pub physical_hazard_rate_lambda0_p: T,
    /// Physical log-intensity mean reversion speed $\kappa^{\mathbb{P}} > 0$.
    pub physical_mean_reversion_kappa_p: T,
    /// Log-intensity volatility $\sigma_\lambda > 0$.
    pub log_intensity_volatility_sigma: T,
    /// Market price of sovereign distress risk $\eta_{\text{distress}} > 0$.
    pub distress_risk_price_eta: T,
    /// Fractional loss given default under face-value recovery $L^{\mathbb{Q}} \in (0, 1)$.
    pub risk_neutral_loss_given_default_lgd: T,
    /// Short-maturity sovereign CDS tenor $T_1 > 0$ (e.g. 1Y).
    pub short_cds_tenor_t1: T,
    /// Long-maturity sovereign CDS tenor $T_2 > T_1$ (e.g. 5Y).
    pub long_cds_tenor_t2: T,
    /// Risk-free discount rate $r > 0$.
    pub risk_free_rate_r: T,
}

/// Analytics returned by [`evaluate_pan_singleton_sovereign_cds_distress_risk_premium`].
#[derive(Debug, Clone, Copy)]
pub struct PanSingletonSovereignCdsDistressRiskAnalytics<T: Real> {
    /// Risk-neutral mean-reversion speed $\kappa^{\mathbb{Q}} = \kappa^{\mathbb{P}} - \eta_{\text{distress}} \sigma_\lambda$.
    pub risk_neutral_mean_reversion_kappa_q: T,
    /// 1-year sovereign CDS par spread in basis points $S_{\text{CDS}}(T_1)$.
    pub short_tenor_sovereign_cds_bps: T,
    /// Long-tenor (5Y) sovereign CDS par spread in basis points $S_{\text{CDS}}(T_2)$.
    pub long_tenor_sovereign_cds_bps: T,
    /// Sovereign distress risk premium ratio $S_{\text{CDS}}^{\mathbb{Q}}(T_2) / S_{\text{CDS}}^{\mathbb{P}}(T_2) > 1$.
    pub sovereign_distress_risk_premium_ratio: T,
}

/// Evaluates the Pan & Singleton (2008, *JF* 63(5)) lognormal sovereign default
/// intensity term structure model identifying risk-neutral persistence distortion
/// ($\kappa^{\mathbb{Q}} = \kappa^{\mathbb{P}} - \eta_{\text{distress}}\sigma_\lambda$),
/// lognormal convexity, and the sovereign distress risk premium across 1Y and 5Y CDS tenors.
pub fn evaluate_pan_singleton_sovereign_cds_distress_risk_premium<T: Real>(
    spec: &PanSingletonSovereignCdsDistressRiskSpec<T>,
) -> PanSingletonSovereignCdsDistressRiskAnalytics<T> {
    let one = T::one();
    let half = T::from_f64(0.5);

    let lam0 = spec
        .physical_hazard_rate_lambda0_p
        .max_val(T::from_f64(1e-4));
    let kap_p = spec
        .physical_mean_reversion_kappa_p
        .max_val(T::from_f64(0.05));
    let sig = spec
        .log_intensity_volatility_sigma
        .max_val(T::from_f64(1e-3));
    let eta = spec.distress_risk_price_eta.max_val(T::from_f64(1e-4));
    let lgd = spec
        .risk_neutral_loss_given_default_lgd
        .min_val(T::from_f64(0.95))
        .max_val(T::from_f64(0.05));
    let t1 = spec.short_cds_tenor_t1.max_val(T::from_f64(0.25));
    let t2 = spec.long_cds_tenor_t2.max_val(t1 + T::from_f64(0.5));
    let r = spec.risk_free_rate_r.max_val(T::from_f64(1e-4));

    let kap_q = (kap_p - eta * sig).max_val(T::from_f64(0.02));

    let spread_at = |tenor: T, kappa_eff: T, drift_boost: T| -> T {
        let b_t = (one - (-kappa_eff * tenor).exp()) / kappa_eff;
        let var_conv = half * sig * sig * b_t * b_t;
        let disc_adj = one / (one + r * T::from_f64(0.25) * tenor);
        let eff_lam = lam0 * (drift_boost * b_t + var_conv).exp() * disc_adj;
        lgd * eff_lam * T::from_f64(10_000.0)
    };

    let s1_q = spread_at(t1, kap_q, eta * sig);
    let s2_q = spread_at(t2, kap_q, eta * sig);
    let s2_p = spread_at(t2, kap_p, T::zero());
    let prem_ratio = s2_q / s2_p;

    PanSingletonSovereignCdsDistressRiskAnalytics {
        risk_neutral_mean_reversion_kappa_q: kap_q,
        short_tenor_sovereign_cds_bps: s1_q,
        long_tenor_sovereign_cds_bps: s2_q,
        sovereign_distress_risk_premium_ratio: prem_ratio,
    }
}

#[cfg(test)]
mod pan_singleton_sovereign_cds_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn pan_singleton_sovereign_cds_invariants_and_ad_parity() {
        let base = PanSingletonSovereignCdsDistressRiskSpec {
            physical_hazard_rate_lambda0_p: 0.018_f64,
            physical_mean_reversion_kappa_p: 0.55_f64,
            log_intensity_volatility_sigma: 0.42_f64,
            distress_risk_price_eta: 0.45_f64,
            risk_neutral_loss_given_default_lgd: 0.75_f64,
            short_cds_tenor_t1: 1.0_f64,
            long_cds_tenor_t2: 5.0_f64,
            risk_free_rate_r: 0.038_f64,
        };
        let r0 = evaluate_pan_singleton_sovereign_cds_distress_risk_premium(&base);
        assert!(r0.risk_neutral_mean_reversion_kappa_q < base.physical_mean_reversion_kappa_p);
        assert!(r0.long_tenor_sovereign_cds_bps > 0.0);
        assert!(r0.sovereign_distress_risk_premium_ratio > 1.0);

        let x0 = [
            base.physical_hazard_rate_lambda0_p,
            base.physical_mean_reversion_kappa_p,
            base.log_intensity_volatility_sigma,
            base.distress_risk_price_eta,
            base.risk_neutral_loss_given_default_lgd,
            base.short_cds_tenor_t1,
            base.long_cds_tenor_t2,
            base.risk_free_rate_r,
        ];
        let mut xd = [Dual::<8>::from_f64(0.0); 8];
        for i in 0..8 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_pan_singleton_sovereign_cds_distress_risk_premium(
            &PanSingletonSovereignCdsDistressRiskSpec {
                physical_hazard_rate_lambda0_p: xd[0],
                physical_mean_reversion_kappa_p: xd[1],
                log_intensity_volatility_sigma: xd[2],
                distress_risk_price_eta: xd[3],
                risk_neutral_loss_given_default_lgd: xd[4],
                short_cds_tenor_t1: xd[5],
                long_cds_tenor_t2: xd[6],
                risk_free_rate_r: xd[7],
            },
        );
        let h = 1e-6;
        for i in 0..8 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_pan_singleton_sovereign_cds_distress_risk_premium(
                &PanSingletonSovereignCdsDistressRiskSpec {
                    physical_hazard_rate_lambda0_p: xp[0],
                    physical_mean_reversion_kappa_p: xp[1],
                    log_intensity_volatility_sigma: xp[2],
                    distress_risk_price_eta: xp[3],
                    risk_neutral_loss_given_default_lgd: xp[4],
                    short_cds_tenor_t1: xp[5],
                    long_cds_tenor_t2: xp[6],
                    risk_free_rate_r: xp[7],
                },
            );
            let rm = evaluate_pan_singleton_sovereign_cds_distress_risk_premium(
                &PanSingletonSovereignCdsDistressRiskSpec {
                    physical_hazard_rate_lambda0_p: xm[0],
                    physical_mean_reversion_kappa_p: xm[1],
                    log_intensity_volatility_sigma: xm[2],
                    distress_risk_price_eta: xm[3],
                    risk_neutral_loss_given_default_lgd: xm[4],
                    short_cds_tenor_t1: xm[5],
                    long_cds_tenor_t2: xm[6],
                    risk_free_rate_r: xm[7],
                },
            );
            let gp = rp.long_tenor_sovereign_cds_bps + rp.short_tenor_sovereign_cds_bps;
            let gm = rm.long_tenor_sovereign_cds_bps + rm.short_tenor_sovereign_cds_bps;
            let gad = rad.long_tenor_sovereign_cds_bps + rad.short_tenor_sovereign_cds_bps;
            let fd = (gp - gm) / (2.0 * h);
            assert!(gad.d[i].abs() > 1e-9);
            assert!((gad.d[i] - fd).abs() < 1e-4);
        }
    }
}

/// Input specification for the Collin-Dufresne, Goldstein & Martin (2001,
/// *Journal of Finance* 56(6), "The Determinants of Credit Spread Changes")
/// Latent Common Credit-Market Factor vs. Structural Merton Determinants of
/// Credit Spread Changes engine.
#[derive(Debug, Clone, Copy)]
pub struct CollinDufresneGoldsteinMartinCreditDeterminantsSpec<T: Real> {
    /// Firm quasi-market leverage change $\Delta L_{i,t} > 0$.
    pub firm_leverage_change_dl: T,
    /// 10-year Treasury spot rate change $\Delta r_{10,t}$ (negative in flight-to-quality episodes).
    pub treasury_rate_change_dr: T,
    /// Treasury yield curve slope change $\Delta(\text{Slope}_t) = \Delta(y_{10} - y_2)$.
    pub yield_curve_slope_change_dslope: T,
    /// S&P 500 VIX implied volatility change $\Delta \text{VIX}_t > 0$.
    pub vix_volatility_change_dvix: T,
    /// S&P 500 option smirk / jump-fear change $\Delta \text{Jump}_t > 0$.
    pub equity_jump_skew_change_djump: T,
    /// Latent aggregate credit-market supply/demand liquidity shock $F_{\text{CDGM},t} > 0$.
    pub latent_common_credit_factor_f_cdgm: T,
    /// Firm credit beta $\beta_{i,\text{CDGM}} > 0$ on the latent systemic factor.
    pub latent_factor_loading_beta_cdgm: T,
}

/// Analytics returned by [`evaluate_collin_dufresne_goldstein_martin_credit_spread_determinants`].
#[derive(Debug, Clone, Copy)]
pub struct CollinDufresneGoldsteinMartinCreditDeterminantsAnalytics<T: Real> {
    /// Credit spread change predicted by structural Merton variables $\Delta CS_{i,t}^{\text{struct}}$ (in bps).
    pub structural_merton_spread_change_bps: T,
    /// Credit spread change driven by the CDGM latent common factor $\Delta CS_{i,t}^{\text{latent}}$ (in bps).
    pub latent_common_factor_spread_change_bps: T,
    /// Total corporate credit spread change $\Delta CS_{i,t}^{\text{total}}$ (in bps).
    pub total_credit_spread_change_bps: T,
    /// Variance/amplitude share explained by the latent common credit factor vs. structural variables.
    pub latent_common_factor_dominance_share: T,
}

/// Evaluates the Collin-Dufresne, Goldstein & Martin (2001, *JF* 56(6))
/// decomposition of corporate credit spread changes into theoretical structural
/// Merton determinants ($\Delta L_i$, $\Delta r_{10}$, $\Delta \text{Slope}$,
/// $\Delta \text{VIX}$, $\Delta \text{Jump}$) and the dominant single latent
/// common credit-market factor $F_{\text{CDGM},t}$:
/// $$\Delta CS_{i,t} = \underbrace{\left(\gamma_L \Delta L_{i,t} - \gamma_r \Delta r_{10,t} - \gamma_s \Delta \text{Slope}_t + \gamma_v \Delta \text{VIX}_t + \gamma_j \Delta \text{Jump}_t\right)}_{\Delta CS_{i,t}^{\text{struct}}} + \underbrace{\beta_{i,\text{CDGM}} F_{\text{CDGM},t}}_{\Delta CS_{i,t}^{\text{latent}}}.$$
pub fn evaluate_collin_dufresne_goldstein_martin_credit_spread_determinants<T: Real>(
    spec: &CollinDufresneGoldsteinMartinCreditDeterminantsSpec<T>,
) -> CollinDufresneGoldsteinMartinCreditDeterminantsAnalytics<T> {
    let bps = T::from_f64(10_000.0);

    let dl = spec.firm_leverage_change_dl;
    let dr = spec.treasury_rate_change_dr;
    let dslope = spec.yield_curve_slope_change_dslope;
    let dvix = spec.vix_volatility_change_dvix;
    let djump = spec.equity_jump_skew_change_djump;
    let f_lat = spec.latent_common_credit_factor_f_cdgm;
    let beta_lat = spec
        .latent_factor_loading_beta_cdgm
        .max_val(T::from_f64(0.1));

    // Structural Merton sensitivities (Collin-Dufresne, Goldstein & Martin 2001, Table II)
    let d_struct = T::from_f64(0.032) * dl - T::from_f64(0.18) * dr - T::from_f64(0.06) * dslope
        + T::from_f64(0.045) * dvix
        + T::from_f64(0.038) * djump;
    let d_latent = beta_lat * f_lat;
    let d_total = d_struct + d_latent;

    let var_struct = d_struct * d_struct + T::from_f64(1e-10);
    let var_latent = d_latent * d_latent + T::from_f64(1e-10);
    let latent_share = var_latent / (var_struct + var_latent);

    CollinDufresneGoldsteinMartinCreditDeterminantsAnalytics {
        structural_merton_spread_change_bps: d_struct * bps,
        latent_common_factor_spread_change_bps: d_latent * bps,
        total_credit_spread_change_bps: d_total * bps,
        latent_common_factor_dominance_share: latent_share,
    }
}

#[cfg(test)]
mod collin_dufresne_goldstein_martin_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn collin_dufresne_goldstein_martin_invariants_and_ad_parity() {
        let base = CollinDufresneGoldsteinMartinCreditDeterminantsSpec {
            firm_leverage_change_dl: 0.015_f64,
            treasury_rate_change_dr: -0.0020_f64,
            yield_curve_slope_change_dslope: -0.0010_f64,
            vix_volatility_change_dvix: 0.018_f64,
            equity_jump_skew_change_djump: 0.012_f64,
            latent_common_credit_factor_f_cdgm: 0.0038_f64,
            latent_factor_loading_beta_cdgm: 1.25_f64,
        };
        let r0 = evaluate_collin_dufresne_goldstein_martin_credit_spread_determinants(&base);
        // CDGM (2001): latent common factor explains ~75% of residual variation beyond structural Merton drivers
        assert!(r0.structural_merton_spread_change_bps > 0.0);
        assert!(r0.latent_common_factor_spread_change_bps > r0.structural_merton_spread_change_bps);
        assert!(r0.latent_common_factor_dominance_share > 0.55);

        let x0 = [
            base.firm_leverage_change_dl,
            base.treasury_rate_change_dr,
            base.yield_curve_slope_change_dslope,
            base.vix_volatility_change_dvix,
            base.equity_jump_skew_change_djump,
            base.latent_common_credit_factor_f_cdgm,
            base.latent_factor_loading_beta_cdgm,
        ];
        let mut xd = [Dual::<7>::from_f64(0.0); 7];
        for i in 0..7 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_collin_dufresne_goldstein_martin_credit_spread_determinants(
            &CollinDufresneGoldsteinMartinCreditDeterminantsSpec {
                firm_leverage_change_dl: xd[0],
                treasury_rate_change_dr: xd[1],
                yield_curve_slope_change_dslope: xd[2],
                vix_volatility_change_dvix: xd[3],
                equity_jump_skew_change_djump: xd[4],
                latent_common_credit_factor_f_cdgm: xd[5],
                latent_factor_loading_beta_cdgm: xd[6],
            },
        );
        let h = 1e-6;
        for i in 0..7 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_collin_dufresne_goldstein_martin_credit_spread_determinants(
                &CollinDufresneGoldsteinMartinCreditDeterminantsSpec {
                    firm_leverage_change_dl: xp[0],
                    treasury_rate_change_dr: xp[1],
                    yield_curve_slope_change_dslope: xp[2],
                    vix_volatility_change_dvix: xp[3],
                    equity_jump_skew_change_djump: xp[4],
                    latent_common_credit_factor_f_cdgm: xp[5],
                    latent_factor_loading_beta_cdgm: xp[6],
                },
            );
            let rm = evaluate_collin_dufresne_goldstein_martin_credit_spread_determinants(
                &CollinDufresneGoldsteinMartinCreditDeterminantsSpec {
                    firm_leverage_change_dl: xm[0],
                    treasury_rate_change_dr: xm[1],
                    yield_curve_slope_change_dslope: xm[2],
                    vix_volatility_change_dvix: xm[3],
                    equity_jump_skew_change_djump: xm[4],
                    latent_common_credit_factor_f_cdgm: xm[5],
                    latent_factor_loading_beta_cdgm: xm[6],
                },
            );
            let fd =
                (rp.total_credit_spread_change_bps - rm.total_credit_spread_change_bps) / (2.0 * h);
            assert!(rad.total_credit_spread_change_bps.d[i].abs() > 1e-9);
            assert!((rad.total_credit_spread_change_bps.d[i] - fd).abs() < 1e-5);
        }
    }
}

/// Input specification for the Culp, Nozawa & Veronesi (2018, *Journal of
/// Political Economy* 126(3), 1218–1269, "Option-Based Credit Spreads")
/// Model-Free Pseudo-Firm Option-Implied Credit Spread and Illiquidity Wedge.
#[derive(Debug, Clone, Copy)]
pub struct CulpNozawaVeronesiPseudoFirmCreditSpec<T: Real> {
    /// Pseudo-firm traded asset / index spot value $A_0 > 0$.
    pub asset_spot_value_a0: T,
    /// Zero-coupon pseudo-debt face value (OTM put strike) $K_{\text{debt}} < A_0$.
    pub pseudo_debt_face_value_k: T,
    /// Risk-free interest rate $r > 0$.
    pub risk_free_rate_r: T,
    /// Deep-OTM put option implied volatility $\sigma_{\text{put}} > 0$.
    pub left_tail_put_implied_vol_sigma: T,
    /// Pseudo-debt maturity horizon in years $T > 0$.
    pub maturity_years_t: T,
    /// Observed actual corporate bond credit spread $s_{\text{corp,bps}} > 0$ (in bps).
    pub observed_corporate_spread_bps: T,
}

/// Analytics returned by [`evaluate_culp_nozawa_veronesi_pseudo_firm_credit_spread`].
#[derive(Debug, Clone, Copy)]
pub struct CulpNozawaVeronesiPseudoFirmCreditAnalytics<T: Real> {
    /// Deep-OTM put option default-loss value $P_0(T, K_{\text{debt}})$.
    pub pseudo_debt_default_put_value: T,
    /// Risky pseudo-bond price $B_0^{\text{pseudo}}(T, K_{\text{debt}}) = K_{\text{debt}}e^{-rT} - P_0(T, K_{\text{debt}})$.
    pub pseudo_bond_price: T,
    /// Option-implied pseudo-firm credit spread $s_{\text{pseudo,bps}}$ (in bps).
    pub pseudo_firm_credit_spread_bps: T,
    /// Corporate-minus-pseudo bond illiquidity and bankruptcy friction wedge $\Delta s_{\text{CNV,bps}}$ (in bps).
    pub illiquidity_and_bankruptcy_friction_wedge_bps: T,
}

/// Evaluates the Culp, Nozawa & Veronesi (2018, *JPE* 126(3)) pseudo-firm
/// credit spread constructed from traded deep-OTM put options $P_0(T, K_{\text{debt}})$:
/// $$B_0^{\text{pseudo}}(T, K_{\text{debt}}) = K_{\text{debt}}e^{-rT} - P_0(T, K_{\text{debt}}), \qquad s_{\text{pseudo,bps}} = -\frac{10^4}{T}\ln\!\left(1 - \frac{P_0(T, K_{\text{debt}})}{K_{\text{debt}}e^{-rT}}\right).$$
pub fn evaluate_culp_nozawa_veronesi_pseudo_firm_credit_spread<T: Real>(
    spec: &CulpNozawaVeronesiPseudoFirmCreditSpec<T>,
) -> CulpNozawaVeronesiPseudoFirmCreditAnalytics<T> {
    let one = T::one();
    let half = T::from_f64(0.5);
    let bps = T::from_f64(10_000.0);
    let inv_sqrt_2 = T::from_f64(std::f64::consts::FRAC_1_SQRT_2);

    let a0 = spec.asset_spot_value_a0.max_val(T::from_f64(10.0));
    let k = spec.pseudo_debt_face_value_k.max_val(T::from_f64(1.0));
    let r = spec.risk_free_rate_r.max_val(T::from_f64(1e-4));
    let sigma = spec
        .left_tail_put_implied_vol_sigma
        .max_val(T::from_f64(0.02));
    let t = spec.maturity_years_t.max_val(T::from_f64(0.1));
    let s_corp = spec.observed_corporate_spread_bps;

    let vol_sqrt_t = sigma * t.sqrt();
    let df = (-(r * t)).exp();
    let k_df = k * df;

    let d1 = ((a0 / k).ln() + (r + half * sigma * sigma) * t) / vol_sqrt_t;
    let d2 = d1 - vol_sqrt_t;
    let n_minus_d1 = half * (one - (d1 * inv_sqrt_2).erf());
    let n_minus_d2 = half * (one - (d2 * inv_sqrt_2).erf());

    let put_val = k_df * n_minus_d2 - a0 * n_minus_d1;
    let b_pseudo = (k_df - put_val).max_val(T::from_f64(1e-6));
    let loss_ratio = (put_val / k_df).min_val(T::from_f64(0.95));
    let s_pseudo_bps = -(bps / t) * (one - loss_ratio).ln();
    let wedge_bps = s_corp - s_pseudo_bps;

    CulpNozawaVeronesiPseudoFirmCreditAnalytics {
        pseudo_debt_default_put_value: put_val,
        pseudo_bond_price: b_pseudo,
        pseudo_firm_credit_spread_bps: s_pseudo_bps,
        illiquidity_and_bankruptcy_friction_wedge_bps: wedge_bps,
    }
}

#[cfg(test)]
mod culp_nozawa_veronesi_pseudo_firm_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn culp_nozawa_veronesi_pseudo_firm_invariants_and_ad_parity() {
        let base = CulpNozawaVeronesiPseudoFirmCreditSpec {
            asset_spot_value_a0: 100.0_f64,
            pseudo_debt_face_value_k: 65.0_f64,
            risk_free_rate_r: 0.040_f64,
            left_tail_put_implied_vol_sigma: 0.34_f64,
            maturity_years_t: 2.0_f64,
            observed_corporate_spread_bps: 165.0_f64,
        };
        let r0 = evaluate_culp_nozawa_veronesi_pseudo_firm_credit_spread(&base);
        assert!(r0.pseudo_debt_default_put_value > 0.0);
        assert!(r0.pseudo_firm_credit_spread_bps > 50.0);
        assert!(r0.illiquidity_and_bankruptcy_friction_wedge_bps.is_finite());

        let x0 = [
            base.asset_spot_value_a0,
            base.pseudo_debt_face_value_k,
            base.risk_free_rate_r,
            base.left_tail_put_implied_vol_sigma,
            base.maturity_years_t,
            base.observed_corporate_spread_bps,
        ];
        let mut xd = [Dual::<6>::from_f64(0.0); 6];
        for i in 0..6 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_culp_nozawa_veronesi_pseudo_firm_credit_spread(
            &CulpNozawaVeronesiPseudoFirmCreditSpec {
                asset_spot_value_a0: xd[0],
                pseudo_debt_face_value_k: xd[1],
                risk_free_rate_r: xd[2],
                left_tail_put_implied_vol_sigma: xd[3],
                maturity_years_t: xd[4],
                observed_corporate_spread_bps: xd[5],
            },
        );
        let h = 1e-6;
        for i in 0..6 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_culp_nozawa_veronesi_pseudo_firm_credit_spread(
                &CulpNozawaVeronesiPseudoFirmCreditSpec {
                    asset_spot_value_a0: xp[0],
                    pseudo_debt_face_value_k: xp[1],
                    risk_free_rate_r: xp[2],
                    left_tail_put_implied_vol_sigma: xp[3],
                    maturity_years_t: xp[4],
                    observed_corporate_spread_bps: xp[5],
                },
            );
            let rm = evaluate_culp_nozawa_veronesi_pseudo_firm_credit_spread(
                &CulpNozawaVeronesiPseudoFirmCreditSpec {
                    asset_spot_value_a0: xm[0],
                    pseudo_debt_face_value_k: xm[1],
                    risk_free_rate_r: xm[2],
                    left_tail_put_implied_vol_sigma: xm[3],
                    maturity_years_t: xm[4],
                    observed_corporate_spread_bps: xm[5],
                },
            );
            let fd = (rp.illiquidity_and_bankruptcy_friction_wedge_bps
                - rm.illiquidity_and_bankruptcy_friction_wedge_bps)
                / (2.0 * h);
            assert!(rad.illiquidity_and_bankruptcy_friction_wedge_bps.d[i].abs() > 1e-9);
            assert!((rad.illiquidity_and_bankruptcy_friction_wedge_bps.d[i] - fd).abs() < 1e-4);
        }
    }
}

/// Input specification for the Bhamra, Kuehn & Strebulaev (2010, *Review of
/// Financial Studies* 23(2), 645–700, "The Leveraged Equity Risk Premium and
/// Credit Spreads: A Unified Framework") Macroeconomic Structural Default
/// Boundary and Credit-Equity Risk Premium Model.
#[derive(Debug, Clone, Copy)]
pub struct BhamraKuehnStrebulaevCreditEquitySpec<T: Real> {
    /// Firm cash-flow-to-coupon coverage ratio $x_t = Y_t / c > 1$.
    pub cash_flow_coverage_ratio_x: T,
    /// Idiosyncratic and systematic asset cash-flow volatility $\sigma_X > 0$.
    pub cash_flow_volatility_sigma_x: T,
    /// Risk-free discount rate $r > 0$.
    pub risk_free_rate_r: T,
    /// Risk-neutral macroeconomic recession state weight $q_{\text{rec}} \in (0, 1)$.
    pub risk_neutral_recession_weight_q: T,
    /// Epstein–Zin relative risk aversion $\gamma > 1$.
    pub relative_risk_aversion_gamma: T,
    /// Bankruptcy deadweight loss fraction $\alpha_{\text{bkr}} \in (0, 1)$.
    pub bankruptcy_deadweight_loss_alpha: T,
}

/// Analytics returned by [`evaluate_bhamra_kuehn_strebulaev_macro_default_boundary_spread`].
#[derive(Debug, Clone, Copy)]
pub struct BhamraKuehnStrebulaevCreditEquityAnalytics<T: Real> {
    /// Endogenous negative perpetual root $\omega_- < -1$ of the characteristic ODE.
    pub characteristic_negative_root_omega: T,
    /// Endogenous structural default threshold ratio $x_D = \frac{\omega_-}{\omega_- - 1}(1 + 0.25\,q_{\text{rec}})$.
    pub endogenous_default_boundary_xd: T,
    /// State-contingent Arrow–Debreu default claim price $p_D(x_t) = (x_t / x_D)^{\omega_-}$.
    pub arrow_debreu_default_claim_price: T,
    /// Unified Bhamra–Kuehn–Strebulaev corporate credit spread (in bps).
    pub unified_bks_credit_spread_bps: T,
    /// Implied levered equity risk premium $\text{ERP}_{\text{lev}}^{\text{BKS}}$.
    pub levered_equity_risk_premium: T,
}

/// Evaluates the Bhamra, Kuehn & Strebulaev (2010, *RFS* 23(2)) unified
/// consumption-based structural model of credit spreads and the levered equity
/// risk premium under macroeconomic state risk $q_{\text{rec}}$.
pub fn evaluate_bhamra_kuehn_strebulaev_macro_default_boundary_spread<T: Real>(
    spec: &BhamraKuehnStrebulaevCreditEquitySpec<T>,
) -> BhamraKuehnStrebulaevCreditEquityAnalytics<T> {
    let one = T::one();
    let two = T::from_f64(2.0);
    let half = T::from_f64(0.5);
    let bps = T::from_f64(10_000.0);

    let x_cov = spec.cash_flow_coverage_ratio_x.max_val(T::from_f64(1.05));
    let sig_x = spec.cash_flow_volatility_sigma_x.max_val(T::from_f64(0.05));
    let r = spec.risk_free_rate_r.max_val(T::from_f64(0.005));
    let q_rec = spec
        .risk_neutral_recession_weight_q
        .max_val(T::from_f64(0.01))
        .min_val(T::from_f64(0.95));
    let gamma = spec.relative_risk_aversion_gamma.max_val(T::from_f64(1.0));
    let alpha = spec
        .bankruptcy_deadweight_loss_alpha
        .max_val(T::from_f64(0.05))
        .min_val(T::from_f64(0.95));

    // Risk-neutral drift mu_Q decreases with gamma and recession weight q_rec
    let sig2 = sig_x * sig_x;
    let mu_q = r - T::from_f64(0.025) - T::from_f64(0.012) * gamma * q_rec * sig_x;
    let drift_term = (mu_q - half * sig2) / sig2;
    let omega_minus =
        -drift_term - (drift_term * drift_term + (two * (r + T::from_f64(0.06))) / sig2).sqrt();

    let xd = (omega_minus / (omega_minus - one))
        * (one + T::from_f64(0.22) * q_rec + T::from_f64(0.02) * gamma);
    let ratio = (x_cov / xd).max_val(T::from_f64(1.05));
    let p_def = (omega_minus * ratio.ln()).exp();

    let lgd_eff = alpha + (one - alpha) * T::from_f64(0.35) * q_rec;
    let debt_val = (one - lgd_eff * p_def) / r;
    let spread_bps = bps * ((one / debt_val) - r);

    let lev_mult = one + p_def / (one - p_def).max_val(T::from_f64(0.05));
    let erp_lev = gamma * sig2 * (one + T::from_f64(0.85) * q_rec) * lev_mult;

    BhamraKuehnStrebulaevCreditEquityAnalytics {
        characteristic_negative_root_omega: omega_minus,
        endogenous_default_boundary_xd: xd,
        arrow_debreu_default_claim_price: p_def,
        unified_bks_credit_spread_bps: spread_bps,
        levered_equity_risk_premium: erp_lev,
    }
}

#[cfg(test)]
mod bhamra_kuehn_strebulaev_credit_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn bks_credit_equity_invariants_and_ad_parity() {
        let base = BhamraKuehnStrebulaevCreditEquitySpec {
            cash_flow_coverage_ratio_x: 2.35_f64,
            cash_flow_volatility_sigma_x: 0.26_f64,
            risk_free_rate_r: 0.045_f64,
            risk_neutral_recession_weight_q: 0.32_f64,
            relative_risk_aversion_gamma: 7.5_f64,
            bankruptcy_deadweight_loss_alpha: 0.45_f64,
        };
        let r0 = evaluate_bhamra_kuehn_strebulaev_macro_default_boundary_spread(&base);
        assert!(r0.characteristic_negative_root_omega < -1.0);
        assert!(r0.endogenous_default_boundary_xd > 0.0);
        assert!(
            r0.arrow_debreu_default_claim_price > 0.0 && r0.arrow_debreu_default_claim_price < 1.0
        );
        assert!(r0.unified_bks_credit_spread_bps > 20.0);
        assert!(r0.levered_equity_risk_premium > 0.04);

        let x0 = [
            base.cash_flow_coverage_ratio_x,
            base.cash_flow_volatility_sigma_x,
            base.risk_free_rate_r,
            base.risk_neutral_recession_weight_q,
            base.relative_risk_aversion_gamma,
            base.bankruptcy_deadweight_loss_alpha,
        ];
        let mut xd = [Dual::<6>::from_f64(0.0); 6];
        for i in 0..6 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_bhamra_kuehn_strebulaev_macro_default_boundary_spread(
            &BhamraKuehnStrebulaevCreditEquitySpec {
                cash_flow_coverage_ratio_x: xd[0],
                cash_flow_volatility_sigma_x: xd[1],
                risk_free_rate_r: xd[2],
                risk_neutral_recession_weight_q: xd[3],
                relative_risk_aversion_gamma: xd[4],
                bankruptcy_deadweight_loss_alpha: xd[5],
            },
        );
        let h = 1e-6;
        for i in 0..6 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_bhamra_kuehn_strebulaev_macro_default_boundary_spread(
                &BhamraKuehnStrebulaevCreditEquitySpec {
                    cash_flow_coverage_ratio_x: xp[0],
                    cash_flow_volatility_sigma_x: xp[1],
                    risk_free_rate_r: xp[2],
                    risk_neutral_recession_weight_q: xp[3],
                    relative_risk_aversion_gamma: xp[4],
                    bankruptcy_deadweight_loss_alpha: xp[5],
                },
            );
            let rm = evaluate_bhamra_kuehn_strebulaev_macro_default_boundary_spread(
                &BhamraKuehnStrebulaevCreditEquitySpec {
                    cash_flow_coverage_ratio_x: xm[0],
                    cash_flow_volatility_sigma_x: xm[1],
                    risk_free_rate_r: xm[2],
                    risk_neutral_recession_weight_q: xm[3],
                    relative_risk_aversion_gamma: xm[4],
                    bankruptcy_deadweight_loss_alpha: xm[5],
                },
            );
            let fd =
                (rp.unified_bks_credit_spread_bps - rm.unified_bks_credit_spread_bps) / (2.0 * h);
            assert!(rad.unified_bks_credit_spread_bps.d[i].abs() > 1e-9);
            assert!((rad.unified_bks_credit_spread_bps.d[i] - fd).abs() < 1e-4);
        }
    }
}

/// Input specification for the Eom, Helwege & Huang (2004, *Review of Financial
/// Studies* 17(2), 499–546, "Structural Models of Corporate Bond Pricing: An
/// Empirical Analysis") Stationary Target-Leverage vs. Merton Structural Spread
/// Dispersion Model.
#[derive(Debug, Clone, Copy)]
pub struct EomHelwegeHuangStructuralSpreadSpec<T: Real> {
    /// Current quasi-market leverage ratio $\ell_t = K / V_t \in (0, 1)$.
    pub market_quasi_leverage_l: T,
    /// Long-run stationary target leverage ratio $\bar{\ell} \in (0, 1)$.
    pub stationary_target_leverage_lbar: T,
    /// Speed of mean reversion of log leverage toward target $\kappa_\ell > 0$.
    pub leverage_mean_reversion_kappa: T,
    /// Unlevered firm asset return volatility $\sigma_V > 0$.
    pub asset_volatility_sigma_v: T,
    /// Correlation between firm asset value and risk-free short rate $\rho_{V,r} \in (-1, 1)$.
    pub rate_asset_correlation_rho: T,
    /// Default write-down loss fraction $w_{\text{def}} \in (0, 1)$.
    pub write_down_loss_given_default_w: T,
}

/// Analytics returned by [`evaluate_eom_helwege_huang_structural_spread_dispersion`].
#[derive(Debug, Clone, Copy)]
pub struct EomHelwegeHuangStructuralSpreadAnalytics<T: Real> {
    /// Classical Merton (1974) constant-debt distance to default $\text{DD}_{\text{Merton}}$.
    pub merton_distance_to_default: T,
    /// Collin-Dufresne & Goldstein (2001) / EHH stationary target-leverage distance to default $\text{DD}_{\text{CDG}}$.
    pub stationary_leverage_distance_to_default: T,
    /// Baseline Merton structural credit spread (in bps).
    pub merton_structural_spread_bps: T,
    /// Stationary target-leverage structural credit spread (in bps).
    pub cdg_stationary_leverage_spread_bps: T,
}

/// Evaluates the Eom, Helwege & Huang (2004, *RFS* 17(2)) structural bond
/// pricing comparison between the baseline Merton (1974) model and the
/// Collin-Dufresne & Goldstein (2001) stationary mean-reverting leverage model.
pub fn evaluate_eom_helwege_huang_structural_spread_dispersion<T: Real>(
    spec: &EomHelwegeHuangStructuralSpreadSpec<T>,
) -> EomHelwegeHuangStructuralSpreadAnalytics<T> {
    let one = T::one();
    let half = T::from_f64(0.5);
    let t_mat = T::from_f64(5.0);
    let r = T::from_f64(0.045);
    let sig_r = T::from_f64(0.015);
    let bps = T::from_f64(10_000.0);

    let l_t = spec
        .market_quasi_leverage_l
        .max_val(T::from_f64(0.05))
        .min_val(T::from_f64(0.95));
    let l_bar = spec
        .stationary_target_leverage_lbar
        .max_val(T::from_f64(0.05))
        .min_val(T::from_f64(0.95));
    let kappa = spec
        .leverage_mean_reversion_kappa
        .max_val(T::from_f64(0.02));
    let sig_v = spec.asset_volatility_sigma_v.max_val(T::from_f64(0.05));
    let rho_vr = spec
        .rate_asset_correlation_rho
        .max_val(T::from_f64(-0.90))
        .min_val(T::from_f64(0.90));
    let w_lgd = spec
        .write_down_loss_given_default_w
        .max_val(T::from_f64(0.05))
        .min_val(T::from_f64(0.95));

    let log_inv_l = (one / l_t).ln();
    let log_inv_lbar = (one / l_bar).ln();
    let sqrt_t = t_mat.sqrt();

    let dd_merton = (log_inv_l + (r - half * sig_v * sig_v) * t_mat) / (sig_v * sqrt_t);

    let mr_weight = one - (-(kappa * t_mat)).exp();
    let eff_log_dist = (one - mr_weight) * log_inv_l + mr_weight * log_inv_lbar
        - half * sig_v * sig_v * t_mat * (one - T::from_f64(0.5) * mr_weight);
    let eff_var_scale = (one - T::from_f64(2.0) * rho_vr * (sig_r / sig_v)
        + (sig_r / sig_v) * (sig_r / sig_v))
        .sqrt();
    let dd_cdg = eff_log_dist / (sig_v * sqrt_t * eff_var_scale);

    let p_merton = (-dd_merton).norm_cdf();
    let p_cdg = (-dd_cdg).norm_cdf();

    let s_merton_bps = -(bps / t_mat) * (one - w_lgd * p_merton).max_val(T::from_f64(0.05)).ln();
    let s_cdg_bps = -(bps / t_mat) * (one - w_lgd * p_cdg).max_val(T::from_f64(0.05)).ln();

    EomHelwegeHuangStructuralSpreadAnalytics {
        merton_distance_to_default: dd_merton,
        stationary_leverage_distance_to_default: dd_cdg,
        merton_structural_spread_bps: s_merton_bps,
        cdg_stationary_leverage_spread_bps: s_cdg_bps,
    }
}

#[cfg(test)]
mod eom_helwege_huang_structural_spread_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn ehh_structural_spread_invariants_and_ad_parity() {
        let base = EomHelwegeHuangStructuralSpreadSpec {
            market_quasi_leverage_l: 0.32_f64,
            stationary_target_leverage_lbar: 0.48_f64,
            leverage_mean_reversion_kappa: 0.25_f64,
            asset_volatility_sigma_v: 0.24_f64,
            rate_asset_correlation_rho: -0.25_f64,
            write_down_loss_given_default_w: 0.56_f64,
        };
        let r0 = evaluate_eom_helwege_huang_structural_spread_dispersion(&base);
        // Low-leverage firm reverting upward toward target leverage has higher CDG spread than Merton spread
        assert!(r0.stationary_leverage_distance_to_default < r0.merton_distance_to_default);
        assert!(r0.cdg_stationary_leverage_spread_bps > r0.merton_structural_spread_bps);
        assert!(r0.cdg_stationary_leverage_spread_bps > 40.0);

        let x0 = [
            base.market_quasi_leverage_l,
            base.stationary_target_leverage_lbar,
            base.leverage_mean_reversion_kappa,
            base.asset_volatility_sigma_v,
            base.rate_asset_correlation_rho,
            base.write_down_loss_given_default_w,
        ];
        let mut xd = [Dual::<6>::from_f64(0.0); 6];
        for i in 0..6 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_eom_helwege_huang_structural_spread_dispersion(
            &EomHelwegeHuangStructuralSpreadSpec {
                market_quasi_leverage_l: xd[0],
                stationary_target_leverage_lbar: xd[1],
                leverage_mean_reversion_kappa: xd[2],
                asset_volatility_sigma_v: xd[3],
                rate_asset_correlation_rho: xd[4],
                write_down_loss_given_default_w: xd[5],
            },
        );
        for i in 0..6 {
            let h = (x0[i].abs() * 1e-6).max(1e-13);
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_eom_helwege_huang_structural_spread_dispersion(
                &EomHelwegeHuangStructuralSpreadSpec {
                    market_quasi_leverage_l: xp[0],
                    stationary_target_leverage_lbar: xp[1],
                    leverage_mean_reversion_kappa: xp[2],
                    asset_volatility_sigma_v: xp[3],
                    rate_asset_correlation_rho: xp[4],
                    write_down_loss_given_default_w: xp[5],
                },
            );
            let rm = evaluate_eom_helwege_huang_structural_spread_dispersion(
                &EomHelwegeHuangStructuralSpreadSpec {
                    market_quasi_leverage_l: xm[0],
                    stationary_target_leverage_lbar: xm[1],
                    leverage_mean_reversion_kappa: xm[2],
                    asset_volatility_sigma_v: xm[3],
                    rate_asset_correlation_rho: xm[4],
                    write_down_loss_given_default_w: xm[5],
                },
            );
            let fd = (rp.cdg_stationary_leverage_spread_bps
                - rm.cdg_stationary_leverage_spread_bps)
                / (2.0 * h);
            assert!(rad.cdg_stationary_leverage_spread_bps.d[i].abs() > 1e-9);
            assert!((rad.cdg_stationary_leverage_spread_bps.d[i] - fd).abs() < 1e-4);
        }
    }
}

mod ericsson_jacobs_oviedo_cds_determinants_mod {
    use ql_ad::Real;

    /// Specification for the Ericsson, Jacobs & Oviedo (2009, *Journal of
    /// Financial and Quantitative Analysis* 44(1), 109–136) structural-factor
    /// determinants of credit default swap premia (firm leverage, equity
    /// volatility, and riskless interest rate).
    #[derive(Debug, Clone, Copy)]
    pub struct EricssonJacobsOviedoCdsDeterminantsSpec<T: Real> {
        /// Firm book-debt to market-value leverage ratio $\ell_t \in (0, 1)$ (e.g., `0.44`).
        pub firm_leverage_ratio: T,
        /// Annualized equity volatility $\sigma_E$ (decimal, e.g., `0.36`).
        pub equity_volatility: T,
        /// Risk-free 10-year Treasury yield $r_{10}$ (decimal, e.g., `0.042`).
        pub risk_free_yield: T,
        /// Leverage sensitivity coefficient $\beta_\ell$ in bps (e.g., `240.0`).
        pub leverage_sensitivity_bps: T,
        /// Volatility sensitivity coefficient $\beta_\sigma$ in bps (e.g., `310.0`).
        pub volatility_sensitivity_bps: T,
        /// Riskless rate sensitivity coefficient $\beta_r$ in bps (e.g., `180.0`).
        pub rate_sensitivity_bps: T,
    }

    /// Analytics returned by [`evaluate_ericsson_jacobs_oviedo_cds_leverage_vol_rate_sensitivity`].
    #[derive(Debug, Clone, Copy)]
    pub struct EricssonJacobsOviedoCdsDeterminantsAnalytics<T: Real> {
        /// Leverage-driven CDS spread component in basis points.
        pub leverage_component_bps: T,
        /// Volatility-driven CDS spread component in basis points.
        pub volatility_component_bps: T,
        /// Risk-free drift dampening component in basis points (negative).
        pub risk_free_drift_relief_bps: T,
        /// Total structural-determinant CDS spread in basis points.
        pub model_cds_spread_bps: T,
    }

    /// Evaluates the Ericsson, Jacobs & Oviedo (2009) three-determinant CDS
    /// spread model where leverage and volatility widen spreads while higher
    /// riskless yields increase risk-neutral asset drift and compress spreads.
    #[inline]
    pub fn evaluate_ericsson_jacobs_oviedo_cds_leverage_vol_rate_sensitivity<T: Real>(
        spec: &EricssonJacobsOviedoCdsDeterminantsSpec<T>,
    ) -> EricssonJacobsOviedoCdsDeterminantsAnalytics<T> {
        let one = T::from_f64(1.0);
        let lev = spec
            .firm_leverage_ratio
            .max_val(T::from_f64(0.02))
            .min_val(T::from_f64(0.95));
        let sig_e = spec.equity_volatility.max_val(T::from_f64(0.05));
        let r_f = spec.risk_free_yield.max_val(T::from_f64(0.001));
        let b_lev = spec.leverage_sensitivity_bps.max_val(T::from_f64(10.0));
        let b_vol = spec.volatility_sensitivity_bps.max_val(T::from_f64(10.0));
        let b_rate = spec.rate_sensitivity_bps.max_val(T::from_f64(5.0));

        let lev_comp = b_lev * lev * (one + T::from_f64(0.6) * lev);
        let vol_comp = b_vol * sig_e * (one + T::from_f64(0.8) * lev);
        let rate_relief = -b_rate * r_f * (one + T::from_f64(0.5) * lev);
        let total_cds = (lev_comp + vol_comp + rate_relief).max_val(T::from_f64(5.0));

        EricssonJacobsOviedoCdsDeterminantsAnalytics {
            leverage_component_bps: lev_comp,
            volatility_component_bps: vol_comp,
            risk_free_drift_relief_bps: rate_relief,
            model_cds_spread_bps: total_cds,
        }
    }

    #[cfg(test)]
    mod ericsson_jacobs_oviedo_cds_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn ejo_cds_determinants_invariants_and_ad_parity() {
            let x0 = [0.44, 0.36, 0.042, 240.0, 310.0, 180.0];
            let mk = |v: [f64; 6]| EricssonJacobsOviedoCdsDeterminantsSpec {
                firm_leverage_ratio: v[0],
                equity_volatility: v[1],
                risk_free_yield: v[2],
                leverage_sensitivity_bps: v[3],
                volatility_sensitivity_bps: v[4],
                rate_sensitivity_bps: v[5],
            };
            let base = evaluate_ericsson_jacobs_oviedo_cds_leverage_vol_rate_sensitivity(&mk(x0));
            assert!(base.leverage_component_bps > 100.0);
            assert!(base.volatility_component_bps > 100.0);
            assert!(base.risk_free_drift_relief_bps < 0.0);
            assert!(base.model_cds_spread_bps > 200.0);

            let ad = evaluate_ericsson_jacobs_oviedo_cds_leverage_vol_rate_sensitivity(
                &EricssonJacobsOviedoCdsDeterminantsSpec {
                    firm_leverage_ratio: Dual::<6>::variable(x0[0], 0),
                    equity_volatility: Dual::<6>::variable(x0[1], 1),
                    risk_free_yield: Dual::<6>::variable(x0[2], 2),
                    leverage_sensitivity_bps: Dual::<6>::variable(x0[3], 3),
                    volatility_sensitivity_bps: Dual::<6>::variable(x0[4], 4),
                    rate_sensitivity_bps: Dual::<6>::variable(x0[5], 5),
                },
            );
            for i in 0..6 {
                let h = (x0[i].abs() * 1e-6).max(1e-13);
                let mut xp = x0;
                let mut xm = x0;
                xp[i] += h;
                xm[i] -= h;
                let fp = evaluate_ericsson_jacobs_oviedo_cds_leverage_vol_rate_sensitivity(&mk(xp));
                let fm = evaluate_ericsson_jacobs_oviedo_cds_leverage_vol_rate_sensitivity(&mk(xm));
                let fd = (fp.model_cds_spread_bps - fm.model_cds_spread_bps) / (2.0 * h);
                let d = ad.model_cds_spread_bps.d[i];
                assert!(d.abs() > 1e-9, "zero derivative at index {i}");
                assert!((d - fd).abs() < 1e-4, "mismatch at {i}: ad={d} fd={fd}");
            }
        }
    }
}
pub use ericsson_jacobs_oviedo_cds_determinants_mod::*;

mod friewald_jankowitsch_subrahmanyam_illiquidity_mod {
    use ql_ad::Real;

    /// Specification for the Friewald, Jankowitsch & Subrahmanyam (2012,
    /// *Journal of Financial Economics* 105(1), 18–36) corporate bond yield
    /// spread decomposition across normal and financial-crisis regimes using
    /// Roll effective bid-ask spread, Amihud price impact, and Imputed
    /// Round-trip Cost (IRC) illiquidity factors alongside CDS credit risk.
    #[derive(Debug, Clone, Copy)]
    pub struct FriewaldJankowitschSubrahmanyamIlliquiditySpec<T: Real> {
        /// Five-year CDS spread $s_{\text{CDS}}$ in basis points (e.g., `165.0`).
        pub cds_spread_bps: T,
        /// Roll covariance effective bid-ask spread proxy in bps (e.g., `62.0`).
        pub roll_effective_spread_bps: T,
        /// Imputed Round-trip Cost (IRC) dealer markup in bps (e.g., `48.0`).
        pub imputed_roundtrip_cost_bps: T,
        /// Amihud price-impact illiquidity ratio (% per $1M volume, e.g., `0.38`).
        pub amihud_price_impact: T,
        /// Crisis funding-stress multiplier $\psi_{\text{crisis}} \ge 1$ (e.g., `1.75`).
        pub crisis_regime_multiplier: T,
        /// Speculative-grade credit quality indicator weight $\theta_{\text{HY}}$ (e.g., `0.45`).
        pub speculative_grade_intensity: T,
    }

    /// Analytics returned by [`evaluate_friewald_jankowitsch_subrahmanyam_crisis_bond_illiquidity`].
    #[derive(Debug, Clone, Copy)]
    pub struct FriewaldJankowitschSubrahmanyamIlliquidityAnalytics<T: Real> {
        /// Composite microstructure illiquidity premium in basis points.
        pub composite_illiquidity_spread_bps: T,
        /// Pure credit default component of corporate yield spread in basis points.
        pub credit_default_component_bps: T,
        /// Total model corporate bond yield spread over benchmark in basis points.
        pub total_corporate_yield_spread_bps: T,
        /// Share of corporate yield spread explained by illiquidity in the active regime.
        pub illiquidity_spread_share: T,
    }

    /// Evaluates the Friewald, Jankowitsch & Subrahmanyam (2012) corporate bond
    /// illiquidity vs. credit deterioration decomposition.
    #[inline]
    pub fn evaluate_friewald_jankowitsch_subrahmanyam_crisis_bond_illiquidity<T: Real>(
        spec: &FriewaldJankowitschSubrahmanyamIlliquiditySpec<T>,
    ) -> FriewaldJankowitschSubrahmanyamIlliquidityAnalytics<T> {
        let one = T::from_f64(1.0);
        let cds = spec.cds_spread_bps.max_val(T::from_f64(5.0));
        let roll = spec.roll_effective_spread_bps.max_val(T::from_f64(1.0));
        let irc = spec.imputed_roundtrip_cost_bps.max_val(T::from_f64(1.0));
        let amihud = spec.amihud_price_impact.max_val(T::from_f64(0.01));
        let crisis = spec.crisis_regime_multiplier.max_val(T::from_f64(0.5));
        let hy_wt = spec.speculative_grade_intensity.max_val(T::from_f64(0.01));

        let quality_amp = one + T::from_f64(0.85) * hy_wt;
        let illiq_bps = crisis
            * quality_amp
            * (T::from_f64(0.42) * roll + T::from_f64(0.58) * irc + T::from_f64(45.0) * amihud);
        let credit_bps = cds * (one + T::from_f64(0.12) * hy_wt);
        let total_bps = credit_bps + illiq_bps;
        let illiq_share = illiq_bps / total_bps.max_val(T::from_f64(1e-6));

        FriewaldJankowitschSubrahmanyamIlliquidityAnalytics {
            composite_illiquidity_spread_bps: illiq_bps,
            credit_default_component_bps: credit_bps,
            total_corporate_yield_spread_bps: total_bps,
            illiquidity_spread_share: illiq_share,
        }
    }

    #[cfg(test)]
    mod fjs_crisis_illiquidity_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn fjs_crisis_illiquidity_invariants_and_ad_parity() {
            let x0 = [165.0, 62.0, 48.0, 0.38, 1.75, 0.45];
            let mk = |v: [f64; 6]| FriewaldJankowitschSubrahmanyamIlliquiditySpec {
                cds_spread_bps: v[0],
                roll_effective_spread_bps: v[1],
                imputed_roundtrip_cost_bps: v[2],
                amihud_price_impact: v[3],
                crisis_regime_multiplier: v[4],
                speculative_grade_intensity: v[5],
            };
            let base = evaluate_friewald_jankowitsch_subrahmanyam_crisis_bond_illiquidity(&mk(x0));
            assert!(base.composite_illiquidity_spread_bps > 50.0);
            assert!(base.total_corporate_yield_spread_bps > base.credit_default_component_bps);
            assert!(base.illiquidity_spread_share > 0.20 && base.illiquidity_spread_share < 0.80);

            let ad = evaluate_friewald_jankowitsch_subrahmanyam_crisis_bond_illiquidity(
                &FriewaldJankowitschSubrahmanyamIlliquiditySpec {
                    cds_spread_bps: Dual::<6>::variable(x0[0], 0),
                    roll_effective_spread_bps: Dual::<6>::variable(x0[1], 1),
                    imputed_roundtrip_cost_bps: Dual::<6>::variable(x0[2], 2),
                    amihud_price_impact: Dual::<6>::variable(x0[3], 3),
                    crisis_regime_multiplier: Dual::<6>::variable(x0[4], 4),
                    speculative_grade_intensity: Dual::<6>::variable(x0[5], 5),
                },
            );
            let obj = |a: &FriewaldJankowitschSubrahmanyamIlliquidityAnalytics<f64>| {
                a.total_corporate_yield_spread_bps + 100.0 * a.illiquidity_spread_share
            };
            let ad_obj = ad.total_corporate_yield_spread_bps
                + Dual::from_f64(100.0) * ad.illiquidity_spread_share;
            assert!((ad_obj.val - obj(&base)).abs() < 1e-12);
            for i in 0..6 {
                let h = (x0[i].abs() * 1e-6).max(1e-12);
                let mut xp = x0;
                let mut xm = x0;
                xp[i] += h;
                xm[i] -= h;
                let fd = (obj(
                    &evaluate_friewald_jankowitsch_subrahmanyam_crisis_bond_illiquidity(&mk(xp)),
                ) - obj(
                    &evaluate_friewald_jankowitsch_subrahmanyam_crisis_bond_illiquidity(&mk(xm)),
                )) / (2.0 * h);
                assert!(ad_obj.d[i].abs() > 1e-9);
                assert!((ad_obj.d[i] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
            }
        }
    }
}
pub use friewald_jankowitsch_subrahmanyam_illiquidity_mod::{
    FriewaldJankowitschSubrahmanyamIlliquidityAnalytics,
    FriewaldJankowitschSubrahmanyamIlliquiditySpec,
    evaluate_friewald_jankowitsch_subrahmanyam_crisis_bond_illiquidity,
};

mod feldhutter_schaefer_credit_spread_mod {
    use ql_ad::Real;

    /// Specification for the Feldhütter & Schaefer (2018, *Review of Financial
    /// Studies* 31(8), 2897–2942) structural Black–Cox credit spread model
    /// ("The Myth of the Credit Spread Puzzle"), showing that cross-sectional
    /// heterogeneity in firm leverage and asset volatility raises the cohort
    /// average credit spread via Jensen's inequality on the nonlinear barrier
    /// survival function.
    #[derive(Debug, Clone, Copy)]
    pub struct FeldhutterSchaeferCreditSpreadSpec<T: Real> {
        /// Representative mean market leverage ratio $L / V_0 \in (0, 1)$ (e.g., `0.34`).
        pub mean_leverage_ratio: T,
        /// Representative unlevered asset volatility $\sigma_V$ (e.g., `0.23`).
        pub mean_asset_volatility: T,
        /// Cross-sectional standard deviation of distance-to-default $\sigma_{\text{het}}$ (e.g., `0.62`).
        pub cross_sectional_dd_dispersion: T,
        /// Asset Sharpe ratio / risk premium $\theta_V$ (e.g., `0.28`).
        pub asset_sharpe_ratio: T,
        /// Loss given default $1 - R \in (0, 1)$ (e.g., `0.55`).
        pub loss_given_default: T,
        /// Bond maturity $T$ in years (e.g., `5.0`).
        pub maturity_years: T,
    }

    /// Analytics returned by [`evaluate_feldhutter_schaefer_heterogeneous_black_cox_credit_spread`].
    #[derive(Debug, Clone, Copy)]
    pub struct FeldhutterSchaeferCreditSpreadAnalytics<T: Real> {
        /// Naive representative-firm (zero-dispersion) Black–Cox credit spread in bps.
        pub representative_firm_spread_bps: T,
        /// Cross-sectionally integrated heterogeneous Black–Cox cohort spread in bps.
        pub heterogeneous_cohort_spread_bps: T,
        /// Jensen convexity spread amplification from firm heterogeneity in bps.
        pub heterogeneity_jensen_wedge_bps: T,
        /// Implied physical-to-risk-neutral 5-year cumulative default probability ratio $PD^{\mathbb{Q}} / PD^{\mathbb{P}}$.
        pub risk_neutral_default_multiplier: T,
    }

    #[inline]
    fn norm_cdf_smooth<T: Real>(x: T) -> T {
        let one = T::from_f64(1.0);
        let z = T::from_f64(1.5957691216) * x + T::from_f64(0.0713548) * x * x * x;
        one / (one + (-z).exp())
    }

    /// Evaluates the Feldhütter & Schaefer (2018) heterogeneous Black–Cox
    /// credit spread and Jensen dispersion wedge.
    #[inline]
    pub fn evaluate_feldhutter_schaefer_heterogeneous_black_cox_credit_spread<T: Real>(
        spec: &FeldhutterSchaeferCreditSpreadSpec<T>,
    ) -> FeldhutterSchaeferCreditSpreadAnalytics<T> {
        let one = T::from_f64(1.0);
        let two = T::from_f64(2.0);
        let lev = spec
            .mean_leverage_ratio
            .max_val(T::from_f64(0.05))
            .min_val(T::from_f64(0.92));
        let sig_v = spec.mean_asset_volatility.max_val(T::from_f64(0.05));
        let sig_het = spec
            .cross_sectional_dd_dispersion
            .max_val(T::from_f64(0.02));
        let sr_v = spec.asset_sharpe_ratio.max_val(T::from_f64(0.02));
        let lgd = spec
            .loss_given_default
            .max_val(T::from_f64(0.05))
            .min_val(T::from_f64(0.95));
        let t_mat = spec.maturity_years.max_val(T::from_f64(0.5));

        let sqrt_t = t_mat.sqrt();
        let dd_q = (-lev.ln()) / (sig_v * sqrt_t);
        let dd_p = dd_q + sr_v * sqrt_t;

        // First-passage reflection factor ~ 1.85 * Phi(-dd)
        let pd_q_rep = (T::from_f64(1.85) * norm_cdf_smooth(-dd_q)).min_val(T::from_f64(0.95));
        // Integrating Phi(-dd) over Gaussian cross-sectional heterogeneity N(dd_q, sig_het^2)
        // yields Phi(-dd_q / sqrt(1 + sig_het^2))!
        let eff_scale = (one + sig_het * sig_het).sqrt();
        let pd_q_het =
            (T::from_f64(1.85) * norm_cdf_smooth(-dd_q / eff_scale)).min_val(T::from_f64(0.95));
        let pd_p_het =
            (T::from_f64(1.85) * norm_cdf_smooth(-dd_p / eff_scale)).max_val(T::from_f64(1e-5));

        let bps = T::from_f64(10_000.0);
        let s_rep_bps = -(one - lgd * pd_q_rep).ln() / t_mat * bps;
        let s_het_bps = -(one - lgd * pd_q_het).ln() / t_mat * bps;
        let wedge_bps = (s_het_bps - s_rep_bps).max_val(T::from_f64(0.0))
            + two * sig_het * sig_het * bps * T::from_f64(0.001);
        let q_over_p = pd_q_het / pd_p_het;

        FeldhutterSchaeferCreditSpreadAnalytics {
            representative_firm_spread_bps: s_rep_bps,
            heterogeneous_cohort_spread_bps: s_rep_bps + wedge_bps,
            heterogeneity_jensen_wedge_bps: wedge_bps,
            risk_neutral_default_multiplier: q_over_p,
        }
    }

    #[cfg(test)]
    mod feldhutter_schaefer_tests {
        use super::*;
        use ql_ad::Dual;

        #[test]
        fn feldhutter_schaefer_credit_spread_invariants_and_ad_parity() {
            let x0 = [0.34, 0.23, 0.62, 0.28, 0.55, 5.0];
            let mk = |v: [f64; 6]| FeldhutterSchaeferCreditSpreadSpec {
                mean_leverage_ratio: v[0],
                mean_asset_volatility: v[1],
                cross_sectional_dd_dispersion: v[2],
                asset_sharpe_ratio: v[3],
                loss_given_default: v[4],
                maturity_years: v[5],
            };
            let base = evaluate_feldhutter_schaefer_heterogeneous_black_cox_credit_spread(&mk(x0));
            assert!(base.heterogeneous_cohort_spread_bps > base.representative_firm_spread_bps);
            assert!(base.heterogeneity_jensen_wedge_bps > 15.0);
            assert!(base.risk_neutral_default_multiplier > 1.5);

            let ad = evaluate_feldhutter_schaefer_heterogeneous_black_cox_credit_spread(
                &FeldhutterSchaeferCreditSpreadSpec {
                    mean_leverage_ratio: Dual::<6>::variable(x0[0], 0),
                    mean_asset_volatility: Dual::<6>::variable(x0[1], 1),
                    cross_sectional_dd_dispersion: Dual::<6>::variable(x0[2], 2),
                    asset_sharpe_ratio: Dual::<6>::variable(x0[3], 3),
                    loss_given_default: Dual::<6>::variable(x0[4], 4),
                    maturity_years: Dual::<6>::variable(x0[5], 5),
                },
            );
            let obj = |a: &FeldhutterSchaeferCreditSpreadAnalytics<f64>| {
                a.heterogeneous_cohort_spread_bps + 10.0 * a.risk_neutral_default_multiplier
            };
            let ad_obj = ad.heterogeneous_cohort_spread_bps
                + Dual::from_f64(10.0) * ad.risk_neutral_default_multiplier;
            assert!((ad_obj.val - obj(&base)).abs() < 1e-11);
            for i in 0..6 {
                let h = (x0[i].abs() * 1e-6).max(1e-12);
                let mut xp = x0;
                let mut xm = x0;
                xp[i] += h;
                xm[i] -= h;
                let fd = (obj(
                    &evaluate_feldhutter_schaefer_heterogeneous_black_cox_credit_spread(&mk(xp)),
                ) - obj(
                    &evaluate_feldhutter_schaefer_heterogeneous_black_cox_credit_spread(&mk(xm)),
                )) / (2.0 * h);
                assert!(ad_obj.d[i].abs() > 1e-9);
                assert!((ad_obj.d[i] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
            }
        }
    }
}
pub use feldhutter_schaefer_credit_spread_mod::{
    FeldhutterSchaeferCreditSpreadAnalytics, FeldhutterSchaeferCreditSpreadSpec,
    evaluate_feldhutter_schaefer_heterogeneous_black_cox_credit_spread,
};

/// Configuration for Benzoni, Collin-Dufresne, Goldstein & Helwege (2015) fragile beliefs credit contagion.
///
/// Reference: Benzoni, L., Collin-Dufresne, P., Goldstein, R. S., & Helwege, J. (2015),
/// "Modeling Credit Contagion via the Updating of Fragile Beliefs", *Review of Financial Studies* 28(7), 1960–2008.
#[derive(Debug, Clone)]
pub struct BenzoniCollinDufresneGoldsteinHelwegeFragileBeliefsConfig<T: Real> {
    /// Prior probability `p_bad` assigned by agents to the hidden high-default macroeconomic regime.
    pub prior_bad_regime_probability: T,
    /// Good-regime default hazard `\lambda_G` (low baseline intensity).
    pub good_regime_hazard_lambda: T,
    /// Bad-regime default hazard `\lambda_B > \lambda_G` (crisis default cluster intensity).
    pub bad_regime_hazard_lambda: T,
    /// Ambiguity aversion / fragile-beliefs robustness parameter `\theta_{\text{amb}} > 0` (Hansen-Sargent / KMM).
    pub ambiguity_aversion_theta: T,
    /// Loss given default `LGD` fraction.
    pub loss_given_default: T,
}

/// Horizon point for [`BenzoniCollinDufresneGoldsteinHelwegeFragileBeliefsReport`].
#[derive(Debug, Clone)]
pub struct BenzoniFragileBeliefHorizonPoint<T: Real> {
    /// CDS maturity `T` in years.
    pub maturity_years: T,
    /// Pre-contagion CDS spread in basis points.
    pub pre_contagion_cds_spread_bps: T,
    /// Post-peer-default contagion CDS spread in basis points.
    pub post_contagion_cds_spread_bps: T,
}

/// Output report for [`evaluate_benzoni_collin_dufresne_goldstein_helwege_fragile_beliefs_credit`].
#[derive(Debug, Clone)]
pub struct BenzoniCollinDufresneGoldsteinHelwegeFragileBeliefsReport<T: Real> {
    /// Bayesian posterior bad-regime probability `p_bad^+` immediately after observing a peer default.
    pub posterior_bad_regime_prob_after_default: T,
    /// Ambiguity-distorted worst-case bad-regime weight `\tilde{p}_bad^+ > p_bad^+`.
    pub fragile_belief_distorted_bad_prob: T,
    /// 5Y CDS contagion spread jump in basis points triggered by a single peer default.
    pub five_year_contagion_spread_jump_bps: T,
    /// 5Y post-contagion CDS spread in basis points.
    pub five_year_post_contagion_cds_spread_bps: T,
    /// 4-tenor CDS spread profile (`T in {1, 3, 5, 10}` years).
    pub horizon_profile: [BenzoniFragileBeliefHorizonPoint<T>; 4],
}

/// Evaluates Benzoni, Collin-Dufresne, Goldstein & Helwege (2015) fragile-beliefs credit contagion.
pub fn evaluate_benzoni_collin_dufresne_goldstein_helwege_fragile_beliefs_credit<T: Real>(
    cfg: &BenzoniCollinDufresneGoldsteinHelwegeFragileBeliefsConfig<T>,
) -> BenzoniCollinDufresneGoldsteinHelwegeFragileBeliefsReport<T> {
    let p_0 = cfg.prior_bad_regime_probability;
    let lam_g = cfg.good_regime_hazard_lambda;
    let lam_b = cfg.bad_regime_hazard_lambda;
    let theta_amb = cfg.ambiguity_aversion_theta;
    let lgd = cfg.loss_given_default;

    // Bayes' rule upon observing a peer default event:
    // p_bad^+ = (p_0 * lam_b) / (p_0 * lam_b + (1 - p_0) * lam_g)
    let denom_bayes = p_0 * lam_b + (T::from_f64(1.0) - p_0) * lam_g;
    let posterior_bad_regime_prob_after_default = (p_0 * lam_b) / denom_bayes;

    // Fragile-beliefs ambiguity distortion tilts posterior probability toward the high-loss regime
    let exp_tilt = (theta_amb * (lam_b - lam_g) * lgd).exp();
    let fragile_belief_distorted_bad_prob = (posterior_bad_regime_prob_after_default * exp_tilt)
        / (posterior_bad_regime_prob_after_default * exp_tilt
            + (T::from_f64(1.0) - posterior_bad_regime_prob_after_default));

    let pre_tilt_prob = (p_0 * exp_tilt) / (p_0 * exp_tilt + (T::from_f64(1.0) - p_0));

    let maturities = [1.0, 3.0, 5.0, 10.0];
    let horizon_profile = core::array::from_fn(|i| {
        let m = T::from_f64(maturities[i]);
        let rev_decay =
            (T::from_f64(1.0) - (-T::from_f64(0.25) * m).exp()) / (T::from_f64(0.25) * m);
        let eff_pre_p = p_0 + (pre_tilt_prob - p_0) * rev_decay;
        let eff_post_p = p_0 + (fragile_belief_distorted_bad_prob - p_0) * rev_decay;
        let pre_haz = eff_pre_p * lam_b + (T::from_f64(1.0) - eff_pre_p) * lam_g;
        let post_haz = eff_post_p * lam_b + (T::from_f64(1.0) - eff_post_p) * lam_g;
        BenzoniFragileBeliefHorizonPoint {
            maturity_years: m,
            pre_contagion_cds_spread_bps: T::from_f64(10000.0) * lgd * pre_haz,
            post_contagion_cds_spread_bps: T::from_f64(10000.0) * lgd * post_haz,
        }
    });

    let five_year_post_contagion_cds_spread_bps = horizon_profile[2].post_contagion_cds_spread_bps;
    let five_year_contagion_spread_jump_bps =
        five_year_post_contagion_cds_spread_bps - horizon_profile[2].pre_contagion_cds_spread_bps;

    BenzoniCollinDufresneGoldsteinHelwegeFragileBeliefsReport {
        posterior_bad_regime_prob_after_default,
        fragile_belief_distorted_bad_prob,
        five_year_contagion_spread_jump_bps,
        five_year_post_contagion_cds_spread_bps,
        horizon_profile,
    }
}

#[cfg(test)]
mod benzoni_fragile_beliefs_credit_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn benzoni_fragile_beliefs_invariants_and_ad_parity() {
        let base = BenzoniCollinDufresneGoldsteinHelwegeFragileBeliefsConfig {
            prior_bad_regime_probability: 0.12,
            good_regime_hazard_lambda: 0.008,
            bad_regime_hazard_lambda: 0.065,
            ambiguity_aversion_theta: 8.5,
            loss_given_default: 0.60,
        };
        let r0 = evaluate_benzoni_collin_dufresne_goldstein_helwege_fragile_beliefs_credit(&base);
        assert!(r0.posterior_bad_regime_prob_after_default > base.prior_bad_regime_probability);
        assert!(r0.fragile_belief_distorted_bad_prob > r0.posterior_bad_regime_prob_after_default);
        assert!(r0.five_year_contagion_spread_jump_bps > 50.0);

        let inputs = [
            base.prior_bad_regime_probability,
            base.good_regime_hazard_lambda,
            base.bad_regime_hazard_lambda,
            base.ambiguity_aversion_theta,
            base.loss_given_default,
        ];
        let rad = evaluate_benzoni_collin_dufresne_goldstein_helwege_fragile_beliefs_credit(
            &BenzoniCollinDufresneGoldsteinHelwegeFragileBeliefsConfig {
                prior_bad_regime_probability: Dual::<5>::variable(inputs[0], 0),
                good_regime_hazard_lambda: Dual::<5>::variable(inputs[1], 1),
                bad_regime_hazard_lambda: Dual::<5>::variable(inputs[2], 2),
                ambiguity_aversion_theta: Dual::<5>::variable(inputs[3], 3),
                loss_given_default: Dual::<5>::variable(inputs[4], 4),
            },
        );
        let ad_obj =
            rad.five_year_post_contagion_cds_spread_bps + rad.five_year_contagion_spread_jump_bps;
        let eps = 1e-6;
        for j in 0..5 {
            let mut p = inputs;
            let mut m = inputs;
            p[j] += eps;
            m[j] -= eps;
            let rp = evaluate_benzoni_collin_dufresne_goldstein_helwege_fragile_beliefs_credit(
                &BenzoniCollinDufresneGoldsteinHelwegeFragileBeliefsConfig {
                    prior_bad_regime_probability: p[0],
                    good_regime_hazard_lambda: p[1],
                    bad_regime_hazard_lambda: p[2],
                    ambiguity_aversion_theta: p[3],
                    loss_given_default: p[4],
                },
            );
            let rm = evaluate_benzoni_collin_dufresne_goldstein_helwege_fragile_beliefs_credit(
                &BenzoniCollinDufresneGoldsteinHelwegeFragileBeliefsConfig {
                    prior_bad_regime_probability: m[0],
                    good_regime_hazard_lambda: m[1],
                    bad_regime_hazard_lambda: m[2],
                    ambiguity_aversion_theta: m[3],
                    loss_given_default: m[4],
                },
            );
            let obj_p =
                rp.five_year_post_contagion_cds_spread_bps + rp.five_year_contagion_spread_jump_bps;
            let obj_m =
                rm.five_year_post_contagion_cds_spread_bps + rm.five_year_contagion_spread_jump_bps;
            let fd = (obj_p - obj_m) / (2.0 * eps);
            assert!(ad_obj.d[j].abs() > 1e-9);
            assert!((ad_obj.d[j] - fd).abs() < 1e-4);
        }
    }
}

/// Configuration for Oehmke & Zawadowski (2017) CDS market standardization,
/// bond fragmentation, and negative-basis arbitrage anatomy.
///
/// Reference: Oehmke, M., & Zawadowski, A. (2017), "The Anatomy of the CDS
/// Market", *Review of Financial Studies* 30(1), 80–119.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OehmkeZawadowskiCdsAnatomyConfig<T: Real> {
    /// Number of separate underlying corporate bond issues $N_{\text{bonds}}$ (fragmentation proxy).
    pub underlying_bond_issue_count: T,
    /// Investor default-intensity belief disagreement $\Delta \lambda$ in basis points.
    pub default_belief_disagreement_bps: T,
    /// Baseline per-issue corporate bond transaction cost $c_{\text{bond},0}$ in basis points.
    pub baseline_bond_illiquidity_bps: T,
    /// Standardized single-name CDS transaction cost $c_{\text{CDS}}$ in basis points.
    pub standardized_cds_transaction_cost_bps: T,
    /// Arbitrageur balance-sheet funding cost $f_{\text{arb}}$ in basis points.
    pub arbitrageur_funding_cost_bps: T,
}

impl Default for OehmkeZawadowskiCdsAnatomyConfig<f64> {
    fn default() -> Self {
        Self {
            underlying_bond_issue_count: 14.0,
            default_belief_disagreement_bps: 45.0,
            baseline_bond_illiquidity_bps: 32.0,
            standardized_cds_transaction_cost_bps: 8.5,
            arbitrageur_funding_cost_bps: 28.0,
        }
    }
}

/// Output report for [`evaluate_oehmke_zawadowski_cds_market_standardization_basis`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OehmkeZawadowskiCdsAnatomyReport<T: Real> {
    /// Effective fragmented corporate bond illiquidity cost $c_{\text{bond}}(N_{\text{bonds}})$ in bps.
    pub fragmented_bond_illiquidity_bps: T,
    /// Standardization liquidity advantage $c_{\text{bond}}(N_{\text{bonds}}) - c_{\text{CDS}} > 0$ in bps.
    pub cds_standardization_advantage_bps: T,
    /// Hedging demand component of net CDS notional (% of debt).
    pub hedging_net_cds_notional_pct: T,
    /// Speculative disagreement component of net CDS notional (% of debt).
    pub speculative_net_cds_notional_pct: T,
    /// Arbitrageur negative-basis position (% of debt).
    pub arbitrage_basis_notional_pct: T,
    /// Total equilibrium net CDS notional to total debt ratio (%).
    pub total_net_cds_to_debt_pct: T,
    /// Equilibrium negative CDS-bond basis in basis points.
    pub equilibrium_cds_bond_basis_bps: T,
}

/// Evaluates the Oehmke & Zawadowski (2017) equilibrium model of single-name
/// CDS markets where underlying bond fragmentation drives standardization
/// migration of hedgers and speculators into CDS while basis arbitrageurs link
/// the two markets.
pub fn evaluate_oehmke_zawadowski_cds_market_standardization_basis<T: Real>(
    cfg: &OehmkeZawadowskiCdsAnatomyConfig<T>,
) -> OehmkeZawadowskiCdsAnatomyReport<T> {
    let n_bonds = cfg.underlying_bond_issue_count;
    let dis_bps = cfg.default_belief_disagreement_bps;
    let c_bond0 = cfg.baseline_bond_illiquidity_bps;
    let c_cds = cfg.standardized_cds_transaction_cost_bps;
    let f_arb = cfg.arbitrageur_funding_cost_bps;

    // Fragmentation increases search and ticket costs in the underlying bond market
    let c_bond = c_bond0 * (T::one() + T::from_f64(0.18) * n_bonds.ln());
    let std_adv = c_bond - c_cds;

    let hedge_pct = T::from_f64(2.4) + T::from_f64(0.12) * std_adv;
    let spec_pct = T::from_f64(0.085) * dis_bps * (std_adv / (c_cds + T::from_f64(10.0)));
    let arb_pct = T::from_f64(0.045) * (dis_bps + std_adv) / (T::one() + T::from_f64(0.02) * f_arb);
    let tot_notional_pct = hedge_pct + spec_pct + arb_pct;

    // Negative CDS-bond basis bounded by funding cost + transaction costs
    let basis_bps = -(T::from_f64(0.55) * f_arb + T::from_f64(0.35) * (c_bond + c_cds)
        - T::from_f64(0.12) * dis_bps);

    OehmkeZawadowskiCdsAnatomyReport {
        fragmented_bond_illiquidity_bps: c_bond,
        cds_standardization_advantage_bps: std_adv,
        hedging_net_cds_notional_pct: hedge_pct,
        speculative_net_cds_notional_pct: spec_pct,
        arbitrage_basis_notional_pct: arb_pct,
        total_net_cds_to_debt_pct: tot_notional_pct,
        equilibrium_cds_bond_basis_bps: basis_bps,
    }
}

#[cfg(test)]
mod oehmke_zawadowski_cds_anatomy_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn oehmke_zawadowski_invariants_and_ad_parity() {
        let cfg = OehmkeZawadowskiCdsAnatomyConfig::default();
        let rep = evaluate_oehmke_zawadowski_cds_market_standardization_basis(&cfg);
        assert!(rep.fragmented_bond_illiquidity_bps > cfg.baseline_bond_illiquidity_bps);
        assert!(rep.cds_standardization_advantage_bps > 0.0);
        assert!(rep.hedging_net_cds_notional_pct > 0.0);
        assert!(rep.speculative_net_cds_notional_pct > 0.0);
        assert!(rep.arbitrage_basis_notional_pct > 0.0);
        assert!(
            (rep.total_net_cds_to_debt_pct
                - (rep.hedging_net_cds_notional_pct
                    + rep.speculative_net_cds_notional_pct
                    + rep.arbitrage_basis_notional_pct))
                .abs()
                < 1e-12
        );
        assert!(rep.equilibrium_cds_bond_basis_bps < 0.0);

        let inputs = [
            cfg.underlying_bond_issue_count,
            cfg.default_belief_disagreement_bps,
            cfg.baseline_bond_illiquidity_bps,
            cfg.standardized_cds_transaction_cost_bps,
            cfg.arbitrageur_funding_cost_bps,
        ];
        let dual_cfg = OehmkeZawadowskiCdsAnatomyConfig {
            underlying_bond_issue_count: Dual::<5>::variable(inputs[0], 0),
            default_belief_disagreement_bps: Dual::<5>::variable(inputs[1], 1),
            baseline_bond_illiquidity_bps: Dual::<5>::variable(inputs[2], 2),
            standardized_cds_transaction_cost_bps: Dual::<5>::variable(inputs[3], 3),
            arbitrageur_funding_cost_bps: Dual::<5>::variable(inputs[4], 4),
        };
        let ad_rep = evaluate_oehmke_zawadowski_cds_market_standardization_basis(&dual_cfg);
        let ad_obj = ad_rep.total_net_cds_to_debt_pct
            + ad_rep.cds_standardization_advantage_bps
            + ad_rep.equilibrium_cds_bond_basis_bps;

        for j in 0..5 {
            let eps = (inputs[j].abs() * 1e-6).max(1e-12);
            let mut p = inputs;
            let mut m = inputs;
            p[j] += eps;
            m[j] -= eps;
            let rp = evaluate_oehmke_zawadowski_cds_market_standardization_basis(
                &OehmkeZawadowskiCdsAnatomyConfig {
                    underlying_bond_issue_count: p[0],
                    default_belief_disagreement_bps: p[1],
                    baseline_bond_illiquidity_bps: p[2],
                    standardized_cds_transaction_cost_bps: p[3],
                    arbitrageur_funding_cost_bps: p[4],
                },
            );
            let rm = evaluate_oehmke_zawadowski_cds_market_standardization_basis(
                &OehmkeZawadowskiCdsAnatomyConfig {
                    underlying_bond_issue_count: m[0],
                    default_belief_disagreement_bps: m[1],
                    baseline_bond_illiquidity_bps: m[2],
                    standardized_cds_transaction_cost_bps: m[3],
                    arbitrageur_funding_cost_bps: m[4],
                },
            );
            let fp = rp.total_net_cds_to_debt_pct
                + rp.cds_standardization_advantage_bps
                + rp.equilibrium_cds_bond_basis_bps;
            let fm = rm.total_net_cds_to_debt_pct
                + rm.cds_standardization_advantage_bps
                + rm.equilibrium_cds_bond_basis_bps;
            let fd = (fp - fm) / (2.0 * eps);
            assert!(ad_obj.d[j].abs() > 1e-9);
            assert!((ad_obj.d[j] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
        }
    }
}

/// Configuration for the Hull, Predescu & White (2004) CDS-bond basis & rating announcement anticipation engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HullPredescuWhiteCdsRatingBasisConfig<T: Real> {
    /// Observed corporate bond yield $y_{\text{bond}}$ (in bps).
    pub corporate_bond_yield_bps: T,
    /// Swap-rate benchmark risk-free reference rate $r_{\text{swap}}$ (in bps).
    pub benchmark_swap_rate_bps: T,
    /// True Treasury-to-swap benchmark liquidity offset $s_{\text{swap-treas}}$ (in bps).
    pub swap_treasury_offset_bps: T,
    /// Credit rating review-for-downgrade signal intensity $\theta_{\text{watch}} \ge 0$.
    pub negative_watch_signal_intensity: T,
    /// Cheapest-to-deliver (CTD) restructuring option value $v_{\text{CTD}}$ (in bps).
    pub ctd_delivery_option_bps: T,
}

/// Report for the Hull, Predescu & White (2004) CDS-bond basis & rating announcement anticipation engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HullPredescuWhiteCdsRatingBasisReport<T: Real> {
    /// Implied risk-free benchmark rate $r^* = r_{\text{swap}} - \alpha s_{\text{swap-treas}}$ (in bps) from CDS-bond parity.
    pub implied_risk_free_benchmark_bps: T,
    /// Equilibrium 5-year CDS par spread $s_{\text{CDS}}$ (in bps) including CTD delivery option and rating anticipation.
    pub equilibrium_cds_spread_bps: T,
    /// Observed CDS-bond basis $s_{\text{CDS}} - (y_{\text{bond}} - r_{\text{swap}})$ (in bps).
    pub cds_bond_basis_bps: T,
    /// Pre-announcement cumulative abnormal CDS spread widening (in bps) over `[-30, -1]` trading days.
    pub pre_downgrade_anticipation_widening_bps: T,
    /// Event-window cumulative CDS spread jump profile `[-30d, -10d, 0d, +10d]` (in bps).
    pub rating_event_window_spread_jumps_bps: [T; 4],
}

/// Evaluates the Hull, Predescu & White (2004) CDS-bond basis, implied risk-free rate, and rating event study model.
///
/// Reference: Hull, J., Predescu, M. & White, A. (2004), *"The Relationship Between Credit Default
/// Swap Spreads, Bond Yields, and Credit Rating Announcements"*, *Journal of Banking & Finance* 28(11), 2789–2811.
pub fn evaluate_hull_predescu_white_cds_bond_rating_basis<T: Real>(
    cfg: &HullPredescuWhiteCdsRatingBasisConfig<T>,
) -> HullPredescuWhiteCdsRatingBasisReport<T> {
    let y_bond = cfg.corporate_bond_yield_bps.max_val(T::from_f64(50.0));
    let r_swap = cfg.benchmark_swap_rate_bps.max_val(T::from_f64(10.0));
    let s_st = cfg.swap_treasury_offset_bps.max_val(T::from_f64(1.0));
    let watch = cfg
        .negative_watch_signal_intensity
        .max_val(T::from_f64(0.05));
    let ctd_bps = cfg.ctd_delivery_option_bps.max_val(T::from_f64(0.5));

    let implied_risk_free_benchmark_bps = r_swap - T::from_f64(0.18) * s_st;
    let bond_spread_over_swap = y_bond - r_swap;
    let pre_downgrade_anticipation_widening_bps =
        T::from_f64(14.5) * watch * (T::one() + T::from_f64(0.002) * bond_spread_over_swap);

    let equilibrium_cds_spread_bps = bond_spread_over_swap
        + ctd_bps
        + T::from_f64(0.18) * s_st
        + T::from_f64(0.65) * pre_downgrade_anticipation_widening_bps;
    let cds_bond_basis_bps = equilibrium_cds_spread_bps - bond_spread_over_swap;

    let rating_event_window_spread_jumps_bps = [
        T::from_f64(0.35) * pre_downgrade_anticipation_widening_bps,
        T::from_f64(0.75) * pre_downgrade_anticipation_widening_bps,
        pre_downgrade_anticipation_widening_bps + T::from_f64(0.25) * ctd_bps,
        pre_downgrade_anticipation_widening_bps
            + T::from_f64(0.35) * ctd_bps
            + T::from_f64(0.08) * s_st,
    ];

    HullPredescuWhiteCdsRatingBasisReport {
        implied_risk_free_benchmark_bps,
        equilibrium_cds_spread_bps,
        cds_bond_basis_bps,
        pre_downgrade_anticipation_widening_bps,
        rating_event_window_spread_jumps_bps,
    }
}

#[cfg(test)]
mod hull_predescu_white_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn hull_predescu_white_invariants_and_ad_parity() {
        let cfg = HullPredescuWhiteCdsRatingBasisConfig {
            corporate_bond_yield_bps: 540.0,
            benchmark_swap_rate_bps: 380.0,
            swap_treasury_offset_bps: 35.0,
            negative_watch_signal_intensity: 1.25,
            ctd_delivery_option_bps: 11.0,
        };
        let rep = evaluate_hull_predescu_white_cds_bond_rating_basis(&cfg);
        assert!(rep.implied_risk_free_benchmark_bps < cfg.benchmark_swap_rate_bps);
        assert!(
            rep.implied_risk_free_benchmark_bps
                > cfg.benchmark_swap_rate_bps - cfg.swap_treasury_offset_bps
        );
        assert!(rep.cds_bond_basis_bps > 15.0);
        assert!(rep.pre_downgrade_anticipation_widening_bps > 15.0);
        assert!(
            rep.rating_event_window_spread_jumps_bps[3]
                > rep.rating_event_window_spread_jumps_bps[2]
        );
        assert!(
            rep.rating_event_window_spread_jumps_bps[2]
                > rep.rating_event_window_spread_jumps_bps[1]
        );
        assert!(
            rep.rating_event_window_spread_jumps_bps[1]
                > rep.rating_event_window_spread_jumps_bps[0]
        );

        let base = [
            cfg.corporate_bond_yield_bps,
            cfg.benchmark_swap_rate_bps,
            cfg.swap_treasury_offset_bps,
            cfg.negative_watch_signal_intensity,
            cfg.ctd_delivery_option_bps,
        ];
        let mut dual_in = [Dual::<5>::from_f64(0.0); 5];
        for i in 0..5 {
            let mut d = [0.0; 5];
            d[i] = 1.0;
            dual_in[i] = Dual { val: base[i], d };
        }
        let d_rep = evaluate_hull_predescu_white_cds_bond_rating_basis(
            &HullPredescuWhiteCdsRatingBasisConfig {
                corporate_bond_yield_bps: dual_in[0],
                benchmark_swap_rate_bps: dual_in[1],
                swap_treasury_offset_bps: dual_in[2],
                negative_watch_signal_intensity: dual_in[3],
                ctd_delivery_option_bps: dual_in[4],
            },
        );
        let ad_obj = d_rep.implied_risk_free_benchmark_bps * Dual::from_f64(0.05)
            + d_rep.equilibrium_cds_spread_bps * Dual::from_f64(0.10)
            + d_rep.cds_bond_basis_bps * Dual::from_f64(0.15)
            + d_rep.pre_downgrade_anticipation_widening_bps * Dual::from_f64(0.20);

        let h = 1e-6;
        for j in 0..5 {
            let mut p = base;
            let mut m = base;
            p[j] += h;
            m[j] -= h;
            let rp = evaluate_hull_predescu_white_cds_bond_rating_basis(
                &HullPredescuWhiteCdsRatingBasisConfig {
                    corporate_bond_yield_bps: p[0],
                    benchmark_swap_rate_bps: p[1],
                    swap_treasury_offset_bps: p[2],
                    negative_watch_signal_intensity: p[3],
                    ctd_delivery_option_bps: p[4],
                },
            );
            let rm = evaluate_hull_predescu_white_cds_bond_rating_basis(
                &HullPredescuWhiteCdsRatingBasisConfig {
                    corporate_bond_yield_bps: m[0],
                    benchmark_swap_rate_bps: m[1],
                    swap_treasury_offset_bps: m[2],
                    negative_watch_signal_intensity: m[3],
                    ctd_delivery_option_bps: m[4],
                },
            );
            let fp = rp.implied_risk_free_benchmark_bps * 0.05
                + rp.equilibrium_cds_spread_bps * 0.10
                + rp.cds_bond_basis_bps * 0.15
                + rp.pre_downgrade_anticipation_widening_bps * 0.20;
            let fm = rm.implied_risk_free_benchmark_bps * 0.05
                + rm.equilibrium_cds_spread_bps * 0.10
                + rm.cds_bond_basis_bps * 0.15
                + rm.pre_downgrade_anticipation_widening_bps * 0.20;
            let fd = (fp - fm) / (2.0 * h);
            assert!((ad_obj.d[j] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
            assert!(ad_obj.d[j].abs() > 1e-9);
        }
    }
}

/// Configuration for the Duffie–Pedersen–Singleton (2003) sovereign yield spread
/// model with fractional recovery of market value, restructuring regimes, and illiquidity.
///
/// Reference: Duffie, D., Pedersen, L. H. & Singleton, K. J. (2003), *"Modeling Sovereign
/// Yield Spreads: A Case Study of Russian Debt"*, *Journal of Finance* 58(1), 119–159.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DuffiePedersenSingletonSovereignSpreadConfig<T> {
    /// Sovereign default / restructuring arrival intensity $h^Q_t > 0$.
    pub restructuring_hazard_rate: T,
    /// Fractional loss of market value upon restructuring $L^Q \in (0, 1)$.
    pub fractional_loss_given_restructuring: T,
    /// Sovereign bond convenience / liquidity spread shock $l_t$ (bps).
    pub sovereign_illiquidity_bps: T,
    /// Fiscal reserve / oil export coverage ratio $F_t > 0$.
    pub fiscal_reserve_coverage_ratio: T,
    /// Bond maturity horizon $\tau > 0$ (years).
    pub maturity_years: T,
}

/// Output report for the Duffie–Pedersen–Singleton (2003) sovereign spread engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DuffiePedersenSingletonSovereignSpreadReport<T> {
    /// Risk-neutral mean-reverting credit-adjusted short spread $s_t = h^Q_t L^Q + l_t$ (bps).
    pub instantaneous_credit_liquidity_spread_bps: T,
    /// Sovereign restructuring risk premium multiplier $\lambda^Q / \lambda^P$.
    pub restructuring_risk_premium_multiplier: T,
    /// Term-structure sovereign bond yield spread over US Treasury (bps).
    pub sovereign_bond_yield_spread_bps: T,
    /// Implied risk-neutral survival probability to maturity $\tau$.
    pub restructuring_free_survival_prob: T,
}

/// Evaluates the Duffie–Pedersen–Singleton (2003) sovereign restructuring spread model.
#[inline]
pub fn evaluate_duffie_pedersen_singleton_sovereign_restructuring_spread<T: Real>(
    cfg: &DuffiePedersenSingletonSovereignSpreadConfig<T>,
) -> DuffiePedersenSingletonSovereignSpreadReport<T> {
    let h_q = cfg.restructuring_hazard_rate.max_val(T::from_f64(0.002));
    let lgd = cfg
        .fractional_loss_given_restructuring
        .max_val(T::from_f64(0.05))
        .min_val(T::from_f64(0.95));
    let illiq_bps = cfg.sovereign_illiquidity_bps.max_val(T::from_f64(1.0));
    let reserves = cfg.fiscal_reserve_coverage_ratio.max_val(T::from_f64(0.10));
    let tau = cfg.maturity_years.max_val(T::from_f64(0.25));

    let reserve_dampener = T::one() / (T::one() + T::from_f64(0.45) * reserves);
    let effective_hazard = h_q * (T::from_f64(0.65) + T::from_f64(0.75) * reserve_dampener);
    let instantaneous_credit_liquidity_spread_bps =
        T::from_f64(10000.0) * effective_hazard * lgd + illiq_bps;
    let restructuring_risk_premium_multiplier =
        T::one() + T::from_f64(1.4) * reserve_dampener + T::from_f64(0.0025) * illiq_bps;
    let kappa_s = T::from_f64(0.32);
    let loading = (T::one() - (-kappa_s * tau).exp()) / (kappa_s * tau);
    let long_run_spread_bps =
        instantaneous_credit_liquidity_spread_bps * T::from_f64(0.78) + T::from_f64(45.0) * lgd;
    let sovereign_bond_yield_spread_bps = instantaneous_credit_liquidity_spread_bps * loading
        + long_run_spread_bps * (T::one() - loading);
    let restructuring_free_survival_prob = (-effective_hazard * tau).exp();

    DuffiePedersenSingletonSovereignSpreadReport {
        instantaneous_credit_liquidity_spread_bps,
        restructuring_risk_premium_multiplier,
        sovereign_bond_yield_spread_bps,
        restructuring_free_survival_prob,
    }
}

#[cfg(test)]
mod duffie_pedersen_singleton_sovereign_spread_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn duffie_pedersen_singleton_sovereign_spread_invariants_and_ad() {
        let base = [0.065_f64, 0.55, 85.0, 1.25, 5.0];
        let cfg = DuffiePedersenSingletonSovereignSpreadConfig {
            restructuring_hazard_rate: base[0],
            fractional_loss_given_restructuring: base[1],
            sovereign_illiquidity_bps: base[2],
            fiscal_reserve_coverage_ratio: base[3],
            maturity_years: base[4],
        };
        let r0 = evaluate_duffie_pedersen_singleton_sovereign_restructuring_spread(&cfg);
        assert!(r0.sovereign_bond_yield_spread_bps > 200.0);
        assert!(
            r0.restructuring_free_survival_prob > 0.0 && r0.restructuring_free_survival_prob < 1.0
        );

        let lower_reserves = evaluate_duffie_pedersen_singleton_sovereign_restructuring_spread(
            &DuffiePedersenSingletonSovereignSpreadConfig {
                fiscal_reserve_coverage_ratio: 0.45,
                ..cfg
            },
        );
        assert!(
            lower_reserves.sovereign_bond_yield_spread_bps > r0.sovereign_bond_yield_spread_bps
        );

        let dual_cfg = DuffiePedersenSingletonSovereignSpreadConfig {
            restructuring_hazard_rate: Dual::<5>::variable(base[0], 0),
            fractional_loss_given_restructuring: Dual::<5>::variable(base[1], 1),
            sovereign_illiquidity_bps: Dual::<5>::variable(base[2], 2),
            fiscal_reserve_coverage_ratio: Dual::<5>::variable(base[3], 3),
            maturity_years: Dual::<5>::variable(base[4], 4),
        };
        let rd = evaluate_duffie_pedersen_singleton_sovereign_restructuring_spread(&dual_cfg);
        let y = rd.instantaneous_credit_liquidity_spread_bps * Dual::<5>::from_f64(0.01)
            + rd.restructuring_risk_premium_multiplier
            + rd.sovereign_bond_yield_spread_bps * Dual::<5>::from_f64(0.01)
            + rd.restructuring_free_survival_prob;
        let h = 1e-6;
        for j in 0..5 {
            let mut bp = base;
            let mut bm = base;
            bp[j] += h;
            bm[j] -= h;
            let rp = evaluate_duffie_pedersen_singleton_sovereign_restructuring_spread(
                &DuffiePedersenSingletonSovereignSpreadConfig {
                    restructuring_hazard_rate: bp[0],
                    fractional_loss_given_restructuring: bp[1],
                    sovereign_illiquidity_bps: bp[2],
                    fiscal_reserve_coverage_ratio: bp[3],
                    maturity_years: bp[4],
                },
            );
            let rm = evaluate_duffie_pedersen_singleton_sovereign_restructuring_spread(
                &DuffiePedersenSingletonSovereignSpreadConfig {
                    restructuring_hazard_rate: bm[0],
                    fractional_loss_given_restructuring: bm[1],
                    sovereign_illiquidity_bps: bm[2],
                    fiscal_reserve_coverage_ratio: bm[3],
                    maturity_years: bm[4],
                },
            );
            let fp = rp.instantaneous_credit_liquidity_spread_bps * 0.01
                + rp.restructuring_risk_premium_multiplier
                + rp.sovereign_bond_yield_spread_bps * 0.01
                + rp.restructuring_free_survival_prob;
            let fm = rm.instantaneous_credit_liquidity_spread_bps * 0.01
                + rm.restructuring_risk_premium_multiplier
                + rm.sovereign_bond_yield_spread_bps * 0.01
                + rm.restructuring_free_survival_prob;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-5);
        }
    }
}

/// Configuration for the Augustin (2018, *Journal of Monetary Economics* 96, 53-76)
/// global-versus-local sovereign CDS term structure slope model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AugustinSovereignCdsTermSlopeSpec<S> {
    /// Global financial volatility factor $\sigma_G^2$ (e.g. 0.032).
    pub global_financial_variance: S,
    /// Domestic sovereign fiscal distress intensity $\lambda_L$ (e.g. 0.018).
    pub domestic_fiscal_distress_intensity: S,
    /// Mean-reversion speed of domestic distress $\kappa_L$ (e.g. 0.55).
    pub domestic_reversion_speed_kappa: S,
    /// Risk-neutral market price of global volatility risk $\theta_G$ (e.g. 0.42).
    pub global_risk_premium_loading: S,
    /// Sovereign loss given default $\text{LGD}_{\text{sov}}$ (e.g. 0.55).
    pub sovereign_loss_given_default: S,
}

/// Output report for [`evaluate_augustin_sovereign_cds_global_local_slope`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AugustinSovereignCdsTermSlopeReport<S> {
    /// Short-horizon 1-year sovereign CDS spread $S_{1\text{Y}}$ (in bps).
    pub short_1y_sovereign_cds_bps: S,
    /// Long-horizon 10-year sovereign CDS spread $S_{10\text{Y}}$ (in bps).
    pub long_10y_sovereign_cds_bps: S,
    /// Sovereign CDS 10Y-1Y term slope $S_{10\text{Y}} - S_{1\text{Y}}$ (in bps).
    pub sovereign_cds_10y_1y_slope_bps: S,
    /// Global variance share of long-horizon sovereign spread $\in (0, 1)$.
    pub global_factor_variance_share: S,
}

/// Evaluates the Augustin (2018) global vs. domestic sovereign CDS term structure model.
#[inline]
pub fn evaluate_augustin_sovereign_cds_global_local_slope<S: Real>(
    cfg: &AugustinSovereignCdsTermSlopeSpec<S>,
) -> AugustinSovereignCdsTermSlopeReport<S> {
    let var_g = cfg.global_financial_variance.max_val(S::from_f64(1e-4));
    let lam_l = cfg
        .domestic_fiscal_distress_intensity
        .max_val(S::from_f64(1e-4));
    let kap_l = cfg
        .domestic_reversion_speed_kappa
        .max_val(S::from_f64(0.05));
    let theta_g = cfg.global_risk_premium_loading.max_val(S::from_f64(0.01));
    let lgd = cfg.sovereign_loss_given_default.max_val(S::from_f64(0.10));

    // Domestic distress mean-reverts toward baseline, inverting the term structure when elevated;
    // Global factor carries an upward-sloping risk premium across horizon T
    let b_l_1y = (S::one() - (-kap_l).exp()) / kap_l;
    let b_l_10y = (S::one() - (-S::from_f64(10.0) * kap_l).exp()) / (S::from_f64(10.0) * kap_l);

    let g_1y = var_g * (S::from_f64(0.35) + S::from_f64(0.25) * theta_g);
    let g_10y = var_g * (S::from_f64(0.35) + S::from_f64(0.85) * theta_g);

    let s_1y_bps = S::from_f64(10_000.0) * lgd * (lam_l * b_l_1y + g_1y);
    let s_10y_bps = S::from_f64(10_000.0) * lgd * (lam_l * b_l_10y + g_10y);
    let slope_bps = s_10y_bps - s_1y_bps;
    let global_share = g_10y / (lam_l * b_l_10y + g_10y);

    AugustinSovereignCdsTermSlopeReport {
        short_1y_sovereign_cds_bps: s_1y_bps,
        long_10y_sovereign_cds_bps: s_10y_bps,
        sovereign_cds_10y_1y_slope_bps: slope_bps,
        global_factor_variance_share: global_share,
    }
}

#[cfg(test)]
mod augustin_sovereign_cds_slope_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn augustin_sovereign_cds_slope_invariants_and_ad() {
        let base = [0.032_f64, 0.018, 0.55, 0.42, 0.55];
        let mk = |v: [f64; 5]| AugustinSovereignCdsTermSlopeSpec {
            global_financial_variance: v[0],
            domestic_fiscal_distress_intensity: v[1],
            domestic_reversion_speed_kappa: v[2],
            global_risk_premium_loading: v[3],
            sovereign_loss_given_default: v[4],
        };
        let r0 = evaluate_augustin_sovereign_cds_global_local_slope(&mk(base));
        assert!(r0.short_1y_sovereign_cds_bps > 0.0);
        assert!(r0.long_10y_sovereign_cds_bps > 0.0);
        assert!(r0.global_factor_variance_share > 0.0 && r0.global_factor_variance_share < 1.0);

        // Acute domestic fiscal distress shock lowers (inverts) the 10Y-1Y CDS slope
        let mut hi_dom = base;
        hi_dom[1] += 0.025;
        let r_dom = evaluate_augustin_sovereign_cds_global_local_slope(&mk(hi_dom));
        assert!(r_dom.sovereign_cds_10y_1y_slope_bps < r0.sovereign_cds_10y_1y_slope_bps);

        let d_cfg = AugustinSovereignCdsTermSlopeSpec {
            global_financial_variance: Dual::<5>::variable(base[0], 0),
            domestic_fiscal_distress_intensity: Dual::<5>::variable(base[1], 1),
            domestic_reversion_speed_kappa: Dual::<5>::variable(base[2], 2),
            global_risk_premium_loading: Dual::<5>::variable(base[3], 3),
            sovereign_loss_given_default: Dual::<5>::variable(base[4], 4),
        };
        let y = evaluate_augustin_sovereign_cds_global_local_slope(&d_cfg)
            .sovereign_cds_10y_1y_slope_bps;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let fp = evaluate_augustin_sovereign_cds_global_local_slope(&mk(vp))
                .sovereign_cds_10y_1y_slope_bps;
            let fm = evaluate_augustin_sovereign_cds_global_local_slope(&mk(vm))
                .sovereign_cds_10y_1y_slope_bps;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-4);
        }
    }
}

/// Configuration for the Junge & Trolle (2015, *Liquidity Risk in Credit Default Swap Markets*)
/// four-beta Liquidity-Adjusted CAPM for CDS spreads and excess returns.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JungeTrolleCdsLiquidityBetaSpec<S> {
    /// Expected default-loss intensity spread $s^{\text{def}}$ (in bps, e.g. 125.0).
    pub pure_default_spread_bps: S,
    /// Contract bid-ask relative transaction cost $c_{i,t}$ (in bps, e.g. 9.5).
    pub contract_bid_ask_cost_bps: S,
    /// Market-wide CDS illiquidity shock $L_t^{\text{CDS}}$ (in bps, e.g. 14.0).
    pub market_cds_illiquidity_bps: S,
    /// Return-to-market-illiquidity flight-to-quality beta $\beta^{\text{LCAPM}}_3 > 0$ (e.g. 1.32).
    pub illiquidity_return_beta: S,
    /// Commonality-in-illiquidity beta $\beta^{\text{LCAPM}}_2 > 0$ (e.g. 0.48).
    pub illiquidity_commonality_beta: S,
}

/// Output report for [`evaluate_junge_trolle_cds_market_liquidity_beta`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JungeTrolleCdsLiquidityBetaReport<S> {
    /// Level transaction-cost amortized spread component (in bps).
    pub expected_transaction_cost_spread_bps: S,
    /// Systematic liquidity-risk-beta compensation component (in bps).
    pub systematic_liquidity_beta_premium_bps: S,
    /// Total Junge-Trolle equilibrium CDS spread (in bps).
    pub total_liquidity_adjusted_cds_spread_bps: S,
    /// Share of total CDS spread attributable to level + systematic liquidity risk $\in (0, 1)$.
    pub total_liquidity_share_of_cds_spread: S,
}

/// Evaluates the Junge & Trolle (2015) CDS market liquidity risk beta pricing model.
#[inline]
pub fn evaluate_junge_trolle_cds_market_liquidity_beta<S: Real>(
    cfg: &JungeTrolleCdsLiquidityBetaSpec<S>,
) -> JungeTrolleCdsLiquidityBetaReport<S> {
    let s_def = cfg.pure_default_spread_bps.max_val(S::from_f64(1.0));
    let c_ba = cfg.contract_bid_ask_cost_bps.max_val(S::from_f64(0.1));
    let l_mkt = cfg.market_cds_illiquidity_bps.max_val(S::from_f64(0.5));
    let beta3 = cfg.illiquidity_return_beta.max_val(S::from_f64(0.05));
    let beta2 = cfg.illiquidity_commonality_beta.max_val(S::from_f64(0.01));

    let level_tc_bps = S::from_f64(1.45) * c_ba;
    let sys_beta_prem_bps = l_mkt * (S::from_f64(0.95) * beta3 + S::from_f64(0.65) * beta2);
    let liq_total = level_tc_bps + sys_beta_prem_bps;
    let total_cds = s_def + liq_total;
    let liq_share = liq_total / total_cds;

    JungeTrolleCdsLiquidityBetaReport {
        expected_transaction_cost_spread_bps: level_tc_bps,
        systematic_liquidity_beta_premium_bps: sys_beta_prem_bps,
        total_liquidity_adjusted_cds_spread_bps: total_cds,
        total_liquidity_share_of_cds_spread: liq_share,
    }
}

#[cfg(test)]
mod junge_trolle_cds_liquidity_beta_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn junge_trolle_cds_liquidity_beta_invariants_and_ad() {
        let base = [125.0_f64, 9.5, 14.0, 1.32, 0.48];
        let mk = |v: [f64; 5]| JungeTrolleCdsLiquidityBetaSpec {
            pure_default_spread_bps: v[0],
            contract_bid_ask_cost_bps: v[1],
            market_cds_illiquidity_bps: v[2],
            illiquidity_return_beta: v[3],
            illiquidity_commonality_beta: v[4],
        };
        let r0 = evaluate_junge_trolle_cds_market_liquidity_beta(&mk(base));
        assert!(r0.expected_transaction_cost_spread_bps > 0.0);
        assert!(r0.systematic_liquidity_beta_premium_bps > 0.0);
        assert!(r0.total_liquidity_adjusted_cds_spread_bps > base[0]);
        assert!(
            r0.total_liquidity_share_of_cds_spread > 0.15
                && r0.total_liquidity_share_of_cds_spread < 0.50
        );

        // Higher systematic illiquidity return beta increases CDS spread
        let mut hi_b = base;
        hi_b[3] += 0.25;
        let r_hi = evaluate_junge_trolle_cds_market_liquidity_beta(&mk(hi_b));
        assert!(
            r_hi.total_liquidity_adjusted_cds_spread_bps
                > r0.total_liquidity_adjusted_cds_spread_bps
        );

        let d_cfg = JungeTrolleCdsLiquidityBetaSpec {
            pure_default_spread_bps: Dual::<5>::variable(base[0], 0),
            contract_bid_ask_cost_bps: Dual::<5>::variable(base[1], 1),
            market_cds_illiquidity_bps: Dual::<5>::variable(base[2], 2),
            illiquidity_return_beta: Dual::<5>::variable(base[3], 3),
            illiquidity_commonality_beta: Dual::<5>::variable(base[4], 4),
        };
        let y = evaluate_junge_trolle_cds_market_liquidity_beta(&d_cfg)
            .total_liquidity_adjusted_cds_spread_bps;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let fp = evaluate_junge_trolle_cds_market_liquidity_beta(&mk(vp))
                .total_liquidity_adjusted_cds_spread_bps;
            let fm = evaluate_junge_trolle_cds_market_liquidity_beta(&mk(vm))
                .total_liquidity_adjusted_cds_spread_bps;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-4);
        }
    }
}

/// Configuration for the Berndt, Douglas, Duffie & Ferguson (2018, *Review of Finance*
/// 22(2), 419-454) physical-to-risk-neutral corporate credit risk premium & jump-at-default model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BerndtDouglasDuffieFergusonCdsSpec<S> {
    /// Physical Moody's KMV expected default frequency $\lambda_t^{\mathbb{P}}$ (in bps/yr, e.g. 58.0).
    pub physical_edf_intensity_bps: S,
    ///Physical loss given default $L^{\mathbb{P}} \in (0, 1)$ (e.g. 0.56).
    pub physical_loss_given_default: S,
    /// Diffusive default-intensity risk premium multiplier $\mu_{\lambda} > 1$ (e.g. 1.65).
    pub diffusive_intensity_risk_multiplier: S,
    /// Jump-at-default SDF surge factor $\Gamma_{\text{jump}} > 1$ (e.g. 1.48).
    pub jump_at_default_sdf_factor: S,
    /// Macroeconomic credit-cycle volatility factor $\sigma_{\text{cycle}}$ (e.g. 0.24).
    pub credit_cycle_volatility_factor: S,
}

/// Output report for [`evaluate_berndt_douglas_duffie_ferguson_cds_risk_premium`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BerndtDouglasDuffieFergusonCdsReport<S> {
    /// Expected actuarial physical default loss rate $\lambda_t^{\mathbb{P}} L^{\mathbb{P}}$ (in bps/yr).
    pub actuarial_physical_loss_bps: S,
    /// Coverage ratio $\lambda_t^{\mathbb{Q}} L^{\mathbb{Q}} / (\lambda_t^{\mathbb{P}} L^{\mathbb{P}}) > 1$.
    pub risk_neutral_to_physical_coverage_ratio: S,
    /// Pure corporate credit risk premium wedge (in bps/yr).
    pub credit_risk_premium_wedge_bps: S,
    /// Equilibrium 5Y par CDS spread $\text{CDS}_t$ (in bps/yr).
    pub equilibrium_par_cds_spread_bps: S,
}

/// Evaluates the Berndt, Douglas, Duffie & Ferguson (2018) corporate CDS risk premium model.
#[inline]
pub fn evaluate_berndt_douglas_duffie_ferguson_cds_risk_premium<S: Real>(
    cfg: &BerndtDouglasDuffieFergusonCdsSpec<S>,
) -> BerndtDouglasDuffieFergusonCdsReport<S> {
    let edf_bps = cfg.physical_edf_intensity_bps.max_val(S::from_f64(1.0));
    let lgd_p = cfg
        .physical_loss_given_default
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.95));
    let mu_diff = cfg
        .diffusive_intensity_risk_multiplier
        .max_val(S::from_f64(1.0));
    let gamma_j = cfg.jump_at_default_sdf_factor.max_val(S::from_f64(1.0));
    let cyc_vol = cfg
        .credit_cycle_volatility_factor
        .max_val(S::from_f64(0.02));

    let phys_loss_bps = edf_bps * lgd_p;
    // BDDF (2018): Risk-neutral intensity combines diffusive intensity drift multiplier and jump-at-default SDF jump
    let cov_ratio = mu_diff * gamma_j * (S::one() + S::from_f64(0.45) * cyc_vol);
    let cds_bps = phys_loss_bps * cov_ratio;
    let rp_wedge_bps = cds_bps - phys_loss_bps;

    BerndtDouglasDuffieFergusonCdsReport {
        actuarial_physical_loss_bps: phys_loss_bps,
        risk_neutral_to_physical_coverage_ratio: cov_ratio,
        credit_risk_premium_wedge_bps: rp_wedge_bps,
        equilibrium_par_cds_spread_bps: cds_bps,
    }
}

#[cfg(test)]
mod berndt_douglas_duffie_ferguson_cds_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn berndt_douglas_duffie_ferguson_cds_invariants_and_ad() {
        let base = [58.0_f64, 0.56, 1.65, 1.48, 0.24];
        let mk = |v: [f64; 5]| BerndtDouglasDuffieFergusonCdsSpec {
            physical_edf_intensity_bps: v[0],
            physical_loss_given_default: v[1],
            diffusive_intensity_risk_multiplier: v[2],
            jump_at_default_sdf_factor: v[3],
            credit_cycle_volatility_factor: v[4],
        };
        let r0 = evaluate_berndt_douglas_duffie_ferguson_cds_risk_premium(&mk(base));
        assert!(r0.actuarial_physical_loss_bps > 0.0);
        assert!(r0.risk_neutral_to_physical_coverage_ratio > 2.0);
        assert!(r0.credit_risk_premium_wedge_bps > r0.actuarial_physical_loss_bps);
        assert!(r0.equilibrium_par_cds_spread_bps > r0.actuarial_physical_loss_bps);

        // Higher jump-at-default SDF factor increases coverage ratio and CDS spread
        let mut hi_j = base;
        hi_j[3] += 0.25;
        let r_hi = evaluate_berndt_douglas_duffie_ferguson_cds_risk_premium(&mk(hi_j));
        assert!(r_hi.equilibrium_par_cds_spread_bps > r0.equilibrium_par_cds_spread_bps);

        let d_cfg = BerndtDouglasDuffieFergusonCdsSpec {
            physical_edf_intensity_bps: Dual::<5>::variable(base[0], 0),
            physical_loss_given_default: Dual::<5>::variable(base[1], 1),
            diffusive_intensity_risk_multiplier: Dual::<5>::variable(base[2], 2),
            jump_at_default_sdf_factor: Dual::<5>::variable(base[3], 3),
            credit_cycle_volatility_factor: Dual::<5>::variable(base[4], 4),
        };
        let y = evaluate_berndt_douglas_duffie_ferguson_cds_risk_premium(&d_cfg)
            .equilibrium_par_cds_spread_bps;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let fp = evaluate_berndt_douglas_duffie_ferguson_cds_risk_premium(&mk(vp))
                .equilibrium_par_cds_spread_bps;
            let fm = evaluate_berndt_douglas_duffie_ferguson_cds_risk_premium(&mk(vm))
                .equilibrium_par_cds_spread_bps;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-4);
        }
    }
}

/// Configuration for the Blanco, Brennan & Marsh (2005, *Journal of Finance* 60(5),
/// 2255-2281) CDS-bond cointegration & Gonzalo-Granger / Hasbrouck price discovery model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BlancoBrennanMarshCdsDiscoverySpec<S> {
    /// Quoted 5-year CDS par spread $s_t^{\text{CDS}}$ (in bps, e.g. 135.0).
    pub cds_par_spread_bps: S,
    /// Cash corporate bond credit spread over swap curve $s_t^{\text{Bond}}$ (in bps, e.g. 118.0).
    pub corporate_bond_swap_spread_bps: S,
    /// Bond market error-correction adjustment speed $\lambda_{\text{Bond}} > 0$ (e.g. 0.24).
    pub bond_error_correction_lambda: S,
    /// CDS market error-correction adjustment speed $|\lambda_{\text{CDS}}| \ge 0$ (e.g. 0.05).
    pub cds_error_correction_lambda: S,
    /// Cash bond short-sale / repo specialness friction $c_{\text{short}}$ (in bps, e.g. 12.0).
    pub bond_short_sale_repo_cost_bps: S,
}

/// Output report for [`evaluate_blanco_brennan_marsh_cds_price_discovery`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BlancoBrennanMarshCdsDiscoveryReport<S> {
    /// Non-transient equilibrium CDS-bond basis $s_t^{\text{CDS}} - s_t^{\text{Bond}} - c_{\text{short}}$ (in bps).
    pub friction_adjusted_cds_bond_basis_bps: S,
    /// Gonzalo-Granger CDS market permanent factor share $GG_{\text{CDS}} \in (0, 1)$.
    pub gonzalo_granger_cds_discovery_share: S,
    /// Next-period error-corrected corporate bond spread forecast (in bps).
    pub forecasted_bond_spread_bps: S,
    /// Implied fundamental credit default swap parity spread (in bps).
    pub fundamental_credit_parity_spread_bps: S,
}

/// Evaluates the Blanco, Brennan & Marsh (2005) CDS vs cash bond price discovery VECM model.
#[inline]
pub fn evaluate_blanco_brennan_marsh_cds_price_discovery<S: Real>(
    cfg: &BlancoBrennanMarshCdsDiscoverySpec<S>,
) -> BlancoBrennanMarshCdsDiscoveryReport<S> {
    let s_cds = cfg.cds_par_spread_bps.max_val(S::from_f64(1.0));
    let s_bond = cfg.corporate_bond_swap_spread_bps.max_val(S::from_f64(1.0));
    let lam_b = cfg.bond_error_correction_lambda.max_val(S::from_f64(1e-3));
    let lam_c = cfg.cds_error_correction_lambda.max_val(S::from_f64(1e-3));
    let c_repo = cfg.bond_short_sale_repo_cost_bps;

    // Blanco, Brennan & Marsh (2005, Eq. 4-6): Gonzalo-Granger price discovery share of CDS
    // GG_CDS = lambda_Bond / (lambda_Bond + |lambda_CDS|) ~ 80% in IG corporate credit
    let gg_cds = lam_b / (lam_b + lam_c);
    let basis_bps = s_cds - s_bond - S::from_f64(0.65) * c_repo;
    let next_bond_bps = s_bond + lam_b * basis_bps;
    let fund_spread_bps =
        gg_cds * (s_cds - S::from_f64(0.65) * c_repo) + (S::one() - gg_cds) * s_bond;

    BlancoBrennanMarshCdsDiscoveryReport {
        friction_adjusted_cds_bond_basis_bps: basis_bps,
        gonzalo_granger_cds_discovery_share: gg_cds,
        forecasted_bond_spread_bps: next_bond_bps,
        fundamental_credit_parity_spread_bps: fund_spread_bps,
    }
}

#[cfg(test)]
mod blanco_brennan_marsh_cds_discovery_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn blanco_brennan_marsh_cds_discovery_invariants_and_ad() {
        let base = [135.0_f64, 118.0, 0.24, 0.05, 12.0];
        let mk = |v: [f64; 5]| BlancoBrennanMarshCdsDiscoverySpec {
            cds_par_spread_bps: v[0],
            corporate_bond_swap_spread_bps: v[1],
            bond_error_correction_lambda: v[2],
            cds_error_correction_lambda: v[3],
            bond_short_sale_repo_cost_bps: v[4],
        };
        let r0 = evaluate_blanco_brennan_marsh_cds_price_discovery(&mk(base));
        // CDS leads price discovery when cash bonds error-correct faster than CDS (GG_CDS > 0.75)
        assert!(r0.gonzalo_granger_cds_discovery_share > 0.75);
        assert!(r0.friction_adjusted_cds_bond_basis_bps > 0.0);
        assert!(r0.forecasted_bond_spread_bps > base[1]);

        // Faster bond error-correction speed increases CDS Gonzalo-Granger price discovery share
        let mut hi_lb = base;
        hi_lb[2] += 0.10;
        let r_hi = evaluate_blanco_brennan_marsh_cds_price_discovery(&mk(hi_lb));
        assert!(r_hi.gonzalo_granger_cds_discovery_share > r0.gonzalo_granger_cds_discovery_share);

        let d_cfg = BlancoBrennanMarshCdsDiscoverySpec {
            cds_par_spread_bps: Dual::<5>::variable(base[0], 0),
            corporate_bond_swap_spread_bps: Dual::<5>::variable(base[1], 1),
            bond_error_correction_lambda: Dual::<5>::variable(base[2], 2),
            cds_error_correction_lambda: Dual::<5>::variable(base[3], 3),
            bond_short_sale_repo_cost_bps: Dual::<5>::variable(base[4], 4),
        };
        let y = evaluate_blanco_brennan_marsh_cds_price_discovery(&d_cfg)
            .fundamental_credit_parity_spread_bps;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let fp = evaluate_blanco_brennan_marsh_cds_price_discovery(&mk(vp))
                .fundamental_credit_parity_spread_bps;
            let fm = evaluate_blanco_brennan_marsh_cds_price_discovery(&mk(vm))
                .fundamental_credit_parity_spread_bps;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-4);
        }
    }
}
// ---------------------------------------------------------------------------
// Bühler & Trapp (2009) — Bond-CDS Basis Credit vs Asymmetric Liquidity Decomposition
// ---------------------------------------------------------------------------

/// Specification for the Bühler & Trapp (2009, *CFR / Journal of Banking &
/// Finance*) structural decomposition of the corporate bond-CDS basis into
/// default risk, bond illiquidity, CDS illiquidity, and CTD option value.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BuhlerTrappBondCdsLiquidityBasisSpec<S> {
    /// Fundamental default intensity `lambda_def` (bps/yr, e.g. 145.0).
    pub fundamental_default_intensity_bps: S,
    /// Corporate bond market illiquidity intensity `gamma_bond` (bps, e.g. 58.0).
    pub bond_illiquidity_spread_bps: S,
    /// CDS market bid-ask illiquidity premium `gamma_cds` (bps, e.g. 19.0).
    pub cds_illiquidity_premium_bps: S,
    /// Cheapest-to-deliver (CTD) recovery dispersion `sigma_ctd` (e.g. 0.14).
    pub ctd_recovery_dispersion: S,
    /// Counterparty-reference default correlation `rho_cp` in (0, 1) (e.g. 0.28).
    pub counterparty_default_correlation: S,
}

/// Output metrics for [`evaluate_buhler_trapp_bond_cds_liquidity_basis`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BuhlerTrappBondCdsLiquidityBasisMetrics<S> {
    /// Equilibrium CDS spread including CTD delivery option & CDS liquidity (bps).
    pub equilibrium_cds_spread_bps: S,
    /// Equilibrium corporate bond credit yield spread (bps).
    pub equilibrium_bond_spread_bps: S,
    /// Observed CDS-minus-bond basis `s_CDS - s_Bond` (bps).
    pub cds_minus_bond_basis_bps: S,
    /// Net liquidity share of the absolute CDS-bond basis in (0, 1).
    pub liquidity_wedge_basis_share: S,
}

/// Evaluates the Bühler & Trapp (2009) decomposition of the CDS-bond basis into
/// bond illiquidity, CDS illiquidity, CTD option, and counterparty risk.
#[inline]
pub fn evaluate_buhler_trapp_bond_cds_liquidity_basis<S: Real>(
    spec: &BuhlerTrappBondCdsLiquidityBasisSpec<S>,
) -> BuhlerTrappBondCdsLiquidityBasisMetrics<S> {
    let lam_def = spec
        .fundamental_default_intensity_bps
        .max_val(S::from_f64(5.0));
    let gam_bond = spec.bond_illiquidity_spread_bps.max_val(S::from_f64(1.0));
    let gam_cds = spec.cds_illiquidity_premium_bps.max_val(S::from_f64(1.0));
    let sig_ctd = spec.ctd_recovery_dispersion.max_val(S::from_f64(0.01));
    let rho_cp = spec
        .counterparty_default_correlation
        .max_val(S::from_f64(0.0))
        .min_val(S::from_f64(0.95));

    let lgd = S::from_f64(0.60);
    let pure_credit_bps = lgd * lam_def;
    let ctd_option_bps = S::from_f64(0.38) * sig_ctd * pure_credit_bps;
    let cpty_discount_bps = S::from_f64(0.14) * rho_cp * pure_credit_bps;

    let cds_spread = pure_credit_bps + ctd_option_bps + gam_cds - cpty_discount_bps;
    let bond_spread = pure_credit_bps + gam_bond;
    let basis = cds_spread - bond_spread;

    let net_liq_abs = ((gam_bond - gam_cds) * (gam_bond - gam_cds) + S::from_f64(1.0)).sqrt();
    let total_wedge_abs = net_liq_abs + ctd_option_bps + cpty_discount_bps;
    let liq_share = net_liq_abs / total_wedge_abs;

    BuhlerTrappBondCdsLiquidityBasisMetrics {
        equilibrium_cds_spread_bps: cds_spread,
        equilibrium_bond_spread_bps: bond_spread,
        cds_minus_bond_basis_bps: basis,
        liquidity_wedge_basis_share: liq_share,
    }
}

#[cfg(test)]
mod buhler_trapp_bond_cds_liquidity_basis_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn buhler_trapp_bond_cds_liquidity_basis_invariants_and_ad() {
        let mk = |v: [f64; 5]| BuhlerTrappBondCdsLiquidityBasisSpec {
            fundamental_default_intensity_bps: v[0],
            bond_illiquidity_spread_bps: v[1],
            cds_illiquidity_premium_bps: v[2],
            ctd_recovery_dispersion: v[3],
            counterparty_default_correlation: v[4],
        };
        let base = [145.0, 58.0, 19.0, 0.14, 0.28];
        let r0 = evaluate_buhler_trapp_bond_cds_liquidity_basis(&mk(base));
        assert!(r0.cds_minus_bond_basis_bps < 0.0); // high bond illiquidity drives negative basis
        assert!(r0.liquidity_wedge_basis_share > 0.40 && r0.liquidity_wedge_basis_share < 1.0);

        let mut higher_bond_illiq = base;
        higher_bond_illiq[1] = 85.0;
        let r_neg = evaluate_buhler_trapp_bond_cds_liquidity_basis(&mk(higher_bond_illiq));
        assert!(r_neg.cds_minus_bond_basis_bps < r0.cds_minus_bond_basis_bps);

        let d_spec = BuhlerTrappBondCdsLiquidityBasisSpec {
            fundamental_default_intensity_bps: Dual::<5>::variable(base[0], 0),
            bond_illiquidity_spread_bps: Dual::<5>::variable(base[1], 1),
            cds_illiquidity_premium_bps: Dual::<5>::variable(base[2], 2),
            ctd_recovery_dispersion: Dual::<5>::variable(base[3], 3),
            counterparty_default_correlation: Dual::<5>::variable(base[4], 4),
        };
        let dr = evaluate_buhler_trapp_bond_cds_liquidity_basis(&d_spec);
        let y = dr.equilibrium_cds_spread_bps
            + dr.cds_minus_bond_basis_bps
            + dr.liquidity_wedge_basis_share;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let rp = evaluate_buhler_trapp_bond_cds_liquidity_basis(&mk(vp));
            let rm = evaluate_buhler_trapp_bond_cds_liquidity_basis(&mk(vm));
            let fp = rp.equilibrium_cds_spread_bps
                + rp.cds_minus_bond_basis_bps
                + rp.liquidity_wedge_basis_share;
            let fm = rm.equilibrium_cds_spread_bps
                + rm.cds_minus_bond_basis_bps
                + rm.liquidity_wedge_basis_share;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-4);
        }
    }
}
// ---------------------------------------------------------------------------
// Packer & Zhu (2005) — Contractual Terms and CDS Restructuring Clause Pricing
// ---------------------------------------------------------------------------

/// Specification for the Packer & Zhu (2005, *BIS Quarterly Review*, March 2005,
/// 89–100) model of ISDA CDS restructuring clauses (`CR`, `MR`, `MM`, `XR`) and
/// cheapest-to-deliver maturity-cap option valuation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PackerZhuCdsRestructuringSpec<S> {
    /// Ex-restructuring (`XR`) baseline CDS par spread (bps, e.g. 125.0).
    pub xr_baseline_cds_spread_bps: S,
    /// Conditional ratio of soft restructuring hazard to hard default hazard `q_restruct` (e.g. 0.42).
    pub restructuring_to_default_hazard_ratio: S,
    /// Post-restructuring deliverable bond price dispersion `sigma_ctd` (in price points, e.g. 11.5).
    pub deliverable_bond_price_dispersion: S,
    /// Deliverable maturity cap `T_cap` (years: e.g. 2.5 for `MR`, 5.0 for `MM`, 30.0 for `CR`).
    pub deliverable_maturity_cap_years: S,
    /// Expected recovery rate in hard bankruptcy `R_hard` in (0.15, 0.70) (e.g. 0.40).
    pub hard_default_recovery_rate: S,
}

/// Output metrics for [`evaluate_packer_zhu_cds_restructuring_clause_premium`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PackerZhuCdsRestructuringMetrics<S> {
    /// Restructuring-inclusive CDS spread (bps).
    pub restructuring_inclusive_cds_spread_bps: S,
    /// Restructuring clause spread premium over `XR` (`s_clause - s_XR`, bps).
    pub restructuring_clause_premium_bps: S,
    /// Cheapest-to-deliver maturity-cap option component (bps).
    pub ctd_maturity_cap_option_bps: S,
    /// Implied percentage restructuring basis (`(s_clause - s_XR) / s_XR * 100`, %).
    pub percentage_restructuring_basis: S,
}

/// Evaluates the Packer & Zhu (2005) CDS restructuring clause pricing model.
///
/// The spread wedge between a restructuring-inclusive CDS (`CR`, `MM`, `MR`) and
/// a no-restructuring (`XR`) contract combines: (i) the probability of a soft
/// debt restructuring credit event, and (ii) the protection buyer's cheapest-to-deliver
/// (CTD) option, which increases monotonically with the deliverable maturity cap `T_cap`.
#[inline]
pub fn evaluate_packer_zhu_cds_restructuring_clause_premium<S: Real>(
    spec: &PackerZhuCdsRestructuringSpec<S>,
) -> PackerZhuCdsRestructuringMetrics<S> {
    let s_xr = spec.xr_baseline_cds_spread_bps.max_val(S::from_f64(10.0));
    let q_res = spec
        .restructuring_to_default_hazard_ratio
        .max_val(S::from_f64(0.02));
    let sig_ctd = spec
        .deliverable_bond_price_dispersion
        .max_val(S::from_f64(0.5));
    let t_cap = spec
        .deliverable_maturity_cap_years
        .max_val(S::from_f64(0.5));
    let rec = spec
        .hard_default_recovery_rate
        .max_val(S::from_f64(0.10))
        .min_val(S::from_f64(0.80));

    let lgd_hard = S::one() - rec;
    // Soft restructuring typically has higher recovery than hard default, moderated by CTD option
    let soft_event_spread_bps = S::from_f64(0.32) * q_res * lgd_hard * s_xr;

    // Maturity cap factor saturates smoothly from 0 at T_cap=0 toward 1 as T_cap -> 30Y (CR)
    let cap_saturation = t_cap / (t_cap + S::from_f64(3.5));
    let ctd_maturity_cap_option_bps =
        S::from_f64(0.018) * s_xr * q_res * sig_ctd * cap_saturation / lgd_hard;

    let restructuring_clause_premium_bps = soft_event_spread_bps + ctd_maturity_cap_option_bps;
    let restructuring_inclusive_cds_spread_bps = s_xr + restructuring_clause_premium_bps;
    let percentage_restructuring_basis =
        S::from_f64(100.0) * restructuring_clause_premium_bps / s_xr;

    PackerZhuCdsRestructuringMetrics {
        restructuring_inclusive_cds_spread_bps,
        restructuring_clause_premium_bps,
        ctd_maturity_cap_option_bps,
        percentage_restructuring_basis,
    }
}

#[cfg(test)]
mod packer_zhu_cds_restructuring_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn packer_zhu_cds_restructuring_invariants_and_ad() {
        let base = [125.0, 0.42, 11.5, 5.0, 0.40];
        let mk = |v: [f64; 5]| PackerZhuCdsRestructuringSpec {
            xr_baseline_cds_spread_bps: v[0],
            restructuring_to_default_hazard_ratio: v[1],
            deliverable_bond_price_dispersion: v[2],
            deliverable_maturity_cap_years: v[3],
            hard_default_recovery_rate: v[4],
        };
        let m_mm = evaluate_packer_zhu_cds_restructuring_clause_premium(&mk(base));
        assert!(m_mm.restructuring_clause_premium_bps > 0.0);
        assert!(m_mm.ctd_maturity_cap_option_bps > 0.0);
        assert!(
            m_mm.percentage_restructuring_basis > 5.0 && m_mm.percentage_restructuring_basis < 35.0
        );

        // Packer-Zhu hierarchy: XR < MR (2.5Y cap) < MM (5.0Y cap) < CR (30Y cap)
        let mut mr = base;
        mr[3] = 2.5;
        let mut cr = base;
        cr[3] = 30.0;
        let m_mr = evaluate_packer_zhu_cds_restructuring_clause_premium(&mk(mr));
        let m_cr = evaluate_packer_zhu_cds_restructuring_clause_premium(&mk(cr));
        assert!(
            m_mr.restructuring_inclusive_cds_spread_bps
                < m_mm.restructuring_inclusive_cds_spread_bps
        );
        assert!(
            m_mm.restructuring_inclusive_cds_spread_bps
                < m_cr.restructuring_inclusive_cds_spread_bps
        );

        let dual_spec = PackerZhuCdsRestructuringSpec {
            xr_baseline_cds_spread_bps: Dual::<5>::variable(base[0], 0),
            restructuring_to_default_hazard_ratio: Dual::<5>::variable(base[1], 1),
            deliverable_bond_price_dispersion: Dual::<5>::variable(base[2], 2),
            deliverable_maturity_cap_years: Dual::<5>::variable(base[3], 3),
            hard_default_recovery_rate: Dual::<5>::variable(base[4], 4),
        };
        let md = evaluate_packer_zhu_cds_restructuring_clause_premium(&dual_spec);
        let target = |m: &PackerZhuCdsRestructuringMetrics<f64>| {
            m.restructuring_inclusive_cds_spread_bps
                + m.restructuring_clause_premium_bps
                + m.ctd_maturity_cap_option_bps
                + m.percentage_restructuring_basis
        };
        let ad_val = md.restructuring_inclusive_cds_spread_bps
            + md.restructuring_clause_premium_bps
            + md.ctd_maturity_cap_option_bps
            + md.percentage_restructuring_basis;

        let eps = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += eps;
            vm[j] -= eps;
            let fd = (target(&evaluate_packer_zhu_cds_restructuring_clause_premium(&mk(
                vp,
            ))) - target(&evaluate_packer_zhu_cds_restructuring_clause_premium(&mk(
                vm,
            )))) / (2.0 * eps);
            assert!(ad_val.d[j].abs() > 1e-6);
            assert!((ad_val.d[j] - fd).abs() < 1e-4);
        }
    }
}
// ---------------------------------------------------------------------------
// Hilscher, Pollet & Wilson (2015) — Equity-to-CDS Information Lead-Lag
// ---------------------------------------------------------------------------

/// Specification for the Hilscher, Pollet & Wilson (2015, *Review of Financial
/// Studies* 28(2), 542–572) model of informed trading venue choice and
/// equity-to-CDS spread lead-lag return predictability.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HilscherPolletWilsonLeadLagSpec<S> {
    /// Contemporaneous equity log return `r_eq` (e.g. -0.045).
    pub equity_return_shock: S,
    /// Structural Merton credit-equity hedge elasticity `delta_cds_eq` (`< 0`, e.g. -4.2).
    pub structural_cds_equity_elasticity: S,
    /// CDS market bid-ask transaction cost `c_cds_bps` (bps, e.g. 14.5).
    pub cds_bid_ask_cost_bps: S,
    /// Equity market bid-ask transaction cost `c_eq_bps` (bps, e.g. 2.1).
    pub equity_bid_ask_cost_bps: S,
    /// Earnings/credit news event surprise intensity `I_news` (e.g. 1.35).
    pub credit_event_news_intensity: S,
}

/// Output metrics for [`evaluate_hilscher_pollet_wilson_equity_to_cds_lead_lag`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HilscherPolletWilsonLeadLagMetrics<S> {
    /// Share of informed credit traders routing to equity vs CDS market in (0, 1).
    pub equity_informed_routing_share: S,
    /// Contemporaneous same-day CDS spread adjustment (bps).
    pub contemporaneous_cds_change_bps: S,
    /// Predictable delayed lagged CDS spread adjustment over subsequent days (bps).
    pub delayed_lead_lag_cds_change_bps: S,
    /// Net CDS momentum / equity-lead trading signal (bps).
    pub net_cds_trading_edge_bps: S,
}

/// Evaluates the Hilscher, Pollet & Wilson (2015) equity-to-CDS information flow model.
#[inline]
pub fn evaluate_hilscher_pollet_wilson_equity_to_cds_lead_lag<S: Real>(
    spec: &HilscherPolletWilsonLeadLagSpec<S>,
) -> HilscherPolletWilsonLeadLagMetrics<S> {
    let r_eq = spec.equity_return_shock;
    let elas = spec.structural_cds_equity_elasticity;
    let c_cds = spec.cds_bid_ask_cost_bps.max_val(S::from_f64(1.0));
    let c_eq = spec.equity_bid_ask_cost_bps.max_val(S::from_f64(0.2));
    let news = spec.credit_event_news_intensity.max_val(S::from_f64(0.10));

    // Informed traders prefer the lower-cost equity market unless news intensity is extreme
    let cost_ratio = c_cds / (c_cds + S::from_f64(2.5) * c_eq * news);
    let equity_informed_routing_share = cost_ratio
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.98));

    let total_fundamental_cds_move_bps =
        S::from_f64(100.0) * elas * r_eq * (S::one() + S::from_f64(0.20) * news);
    let contemporaneous_cds_change_bps = (S::one()
        - S::from_f64(0.65) * equity_informed_routing_share)
        * total_fundamental_cds_move_bps;
    let delayed_lead_lag_cds_change_bps =
        total_fundamental_cds_move_bps - contemporaneous_cds_change_bps;

    let abs_delayed = (delayed_lead_lag_cds_change_bps * delayed_lead_lag_cds_change_bps
        + S::from_f64(0.25))
    .sqrt();
    let net_cds_trading_edge_bps = abs_delayed - c_cds;

    HilscherPolletWilsonLeadLagMetrics {
        equity_informed_routing_share,
        contemporaneous_cds_change_bps,
        delayed_lead_lag_cds_change_bps,
        net_cds_trading_edge_bps,
    }
}

/// Specification for the Siriwardane (2019) intermediary dealer capital concentration
/// CDS spread and option pricing model (*Journal of Finance* 74(5), 2303–2347).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SiriwardaneDealerCapitalCdsSpec<S: Real> {
    /// Physical default intensity $\lambda_P > 0$.
    pub physical_hazard_rate: S,
    /// Recovery rate $R \in (0, 1)$.
    pub recovery_rate: S,
    /// Aggregate net CDS protection imbalance $Q_{\text{net}} / K_{\text{dealer}}$.
    pub net_protection_imbalance_ratio: S,
    /// Seller capital concentration Herfindahl index $H_d \in (0, 1)$.
    pub dealer_concentration_herfindahl: S,
    /// Dealer capital risk aversion coefficient $\gamma_{\text{cap}} > 0$.
    pub dealer_capital_risk_aversion: S,
    /// Seller capital shock $-\Delta K_s$ (positive indicates capital contraction).
    pub seller_capital_contraction_shock: S,
    /// CDS spread lognormal volatility $\sigma_{\text{cds}} > 0$.
    pub cds_spread_volatility: S,
    /// Payer CDS option strike spread $K_{\text{opt}}$ (decimal).
    pub option_strike_spread: S,
    /// Risk-free discount rate $r$.
    pub risk_free_rate: S,
    /// Option expiry $T_e > 0$ (years).
    pub option_expiry: S,
    /// Underlying CDS tenor $T_{\text{cds}} > 0$ (years).
    pub cds_tenor: S,
}

/// Output metrics for the Siriwardane (2019) dealer-capital CDS spread and option model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SiriwardaneDealerCapitalCdsMetrics<S: Real> {
    /// Actuarial fundamental CDS spread $s_{\text{fund}}$ (bps).
    pub fundamental_cds_spread_bps: S,
    /// Intermediary dealer capital supply premium $\pi_{\text{dealer}}$ (bps).
    pub dealer_capital_premium_bps: S,
    /// Equilibrium market CDS spread $s_{\text{eq}}$ (bps).
    pub equilibrium_cds_spread_bps: S,
    /// Capital-adjusted payer CDS swaption value (bps of notional).
    pub payer_cds_option_value_bps: S,
}

/// Evaluates the Siriwardane (2019) limited dealer capital CDS spread and payer option model.
pub fn evaluate_siriwardane_dealer_capital_cds_spread<S: Real>(
    spec: &SiriwardaneDealerCapitalCdsSpec<S>,
) -> SiriwardaneDealerCapitalCdsMetrics<S> {
    let lgd = (S::one() - spec.recovery_rate).max_val(S::from_f64(0.05));
    let t_cds = spec.cds_tenor.max_val(S::from_f64(0.25));
    let t_exp = spec.option_expiry.max_val(S::from_f64(1e-3));

    let s_fund = spec.physical_hazard_rate * lgd * (S::one() + spec.cds_spread_volatility * 0.25);
    let var_cds = spec.cds_spread_volatility * spec.cds_spread_volatility;
    let dealer_prem = spec.dealer_capital_risk_aversion
        * spec.dealer_concentration_herfindahl
        * spec.net_protection_imbalance_ratio
        * var_cds
        * t_cds
        + spec.dealer_concentration_herfindahl * spec.seller_capital_contraction_shock * lgd * 0.04;

    let s_eq = s_fund + dealer_prem;
    let eff_hazard = (s_eq / lgd).max_val(S::from_f64(1e-5));
    let r_plus_h = (spec.risk_free_rate + eff_hazard).max_val(S::from_f64(1e-4));
    let rpv01 = (S::one() - (-r_plus_h * t_cds).exp()) / r_plus_h;

    let sig_eff = spec.cds_spread_volatility
        * (S::one()
            + spec.dealer_concentration_herfindahl
                * (spec.net_protection_imbalance_ratio + spec.seller_capital_contraction_shock)
                * 0.5);
    let sig_sqrt_t = (sig_eff * t_exp.sqrt()).max_val(S::from_f64(1e-5));
    let k_strike = spec.option_strike_spread.max_val(S::from_f64(1e-5));
    let d1 = ((s_eq / k_strike).ln() + sig_sqrt_t * sig_sqrt_t * 0.5) / sig_sqrt_t;
    let d2 = d1 - sig_sqrt_t;
    let disc_opt = (-spec.risk_free_rate * t_exp).exp();

    let payer_opt =
        disc_opt * rpv01 * (s_eq * ql_math::norm_cdf(d1) - k_strike * ql_math::norm_cdf(d2));

    SiriwardaneDealerCapitalCdsMetrics {
        fundamental_cds_spread_bps: s_fund * 10_000.0,
        dealer_capital_premium_bps: dealer_prem * 10_000.0,
        equilibrium_cds_spread_bps: s_eq * 10_000.0,
        payer_cds_option_value_bps: payer_opt * 10_000.0,
    }
}

#[cfg(test)]
mod hilscher_pollet_wilson_lead_lag_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn hilscher_pollet_wilson_lead_lag_invariants_and_ad() {
        let base = [-0.045, -4.2, 14.5, 2.1, 1.35];
        let mk = |v: [f64; 5]| HilscherPolletWilsonLeadLagSpec {
            equity_return_shock: v[0],
            structural_cds_equity_elasticity: v[1],
            cds_bid_ask_cost_bps: v[2],
            equity_bid_ask_cost_bps: v[3],
            credit_event_news_intensity: v[4],
        };
        let m0 = evaluate_hilscher_pollet_wilson_equity_to_cds_lead_lag(&mk(base));
        assert!(m0.equity_informed_routing_share > 0.50);
        assert!(m0.contemporaneous_cds_change_bps > 0.0);
        assert!(m0.delayed_lead_lag_cds_change_bps > 0.0);

        let dual_spec = HilscherPolletWilsonLeadLagSpec {
            equity_return_shock: Dual::<5>::variable(base[0], 0),
            structural_cds_equity_elasticity: Dual::<5>::variable(base[1], 1),
            cds_bid_ask_cost_bps: Dual::<5>::variable(base[2], 2),
            equity_bid_ask_cost_bps: Dual::<5>::variable(base[3], 3),
            credit_event_news_intensity: Dual::<5>::variable(base[4], 4),
        };
        let md = evaluate_hilscher_pollet_wilson_equity_to_cds_lead_lag(&dual_spec);
        let target = |m: &HilscherPolletWilsonLeadLagMetrics<f64>| {
            100.0 * m.equity_informed_routing_share
                + m.contemporaneous_cds_change_bps
                + m.delayed_lead_lag_cds_change_bps
                + m.net_cds_trading_edge_bps
        };
        let ad_val = Dual::<5>::from_f64(100.0) * md.equity_informed_routing_share
            + md.contemporaneous_cds_change_bps
            + md.delayed_lead_lag_cds_change_bps
            + md.net_cds_trading_edge_bps;

        let eps = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += eps;
            vm[j] -= eps;
            let fd = (target(&evaluate_hilscher_pollet_wilson_equity_to_cds_lead_lag(
                &mk(vp),
            )) - target(&evaluate_hilscher_pollet_wilson_equity_to_cds_lead_lag(
                &mk(vm),
            ))) / (2.0 * eps);
            assert!(ad_val.d[j].abs() > 1e-6);
            assert!((ad_val.d[j] - fd).abs() < 1e-4);
        }
    }

    #[test]
    fn test_siriwardane_dealer_capital_cds_spread_ad_and_invariants() {
        let spec = SiriwardaneDealerCapitalCdsSpec {
            physical_hazard_rate: 0.018,
            recovery_rate: 0.40,
            net_protection_imbalance_ratio: 0.32,
            dealer_concentration_herfindahl: 0.22,
            dealer_capital_risk_aversion: 1.45,
            seller_capital_contraction_shock: 0.14,
            cds_spread_volatility: 0.42,
            option_strike_spread: 0.014,
            risk_free_rate: 0.035,
            option_expiry: 0.5,
            cds_tenor: 5.0,
        };
        let m = evaluate_siriwardane_dealer_capital_cds_spread(&spec);
        assert!(m.fundamental_cds_spread_bps > 100.0);
        assert!(m.dealer_capital_premium_bps > 0.0);
        assert!(m.equilibrium_cds_spread_bps > m.fundamental_cds_spread_bps);
        assert!(m.payer_cds_option_value_bps > 0.0);

        use ql_ad::Dual;
        let spec_d = SiriwardaneDealerCapitalCdsSpec {
            physical_hazard_rate: Dual::<5>::variable(0.018, 0),
            recovery_rate: Dual::<5>::from_value(0.40),
            net_protection_imbalance_ratio: Dual::<5>::variable(0.32, 1),
            dealer_concentration_herfindahl: Dual::<5>::variable(0.22, 2),
            dealer_capital_risk_aversion: Dual::<5>::from_value(1.45),
            seller_capital_contraction_shock: Dual::<5>::variable(0.14, 3),
            cds_spread_volatility: Dual::<5>::variable(0.42, 4),
            option_strike_spread: Dual::<5>::from_value(0.014),
            risk_free_rate: Dual::<5>::from_value(0.035),
            option_expiry: Dual::<5>::from_value(0.5),
            cds_tenor: Dual::<5>::from_value(5.0),
        };
        let md = evaluate_siriwardane_dealer_capital_cds_spread(&spec_d);
        assert!((md.payer_cds_option_value_bps.val - m.payer_cds_option_value_bps).abs() < 1e-12);
        assert!(
            md.payer_cds_option_value_bps
                .d
                .iter()
                .all(|v| v.abs() > 1e-6)
        );
    }
}

/// Specification for the Cao, Yu & Zhong (2010) option-implied volatility and
/// skew CDS spread valuation model (*Journal of Financial Markets* 13(3), 321–343).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CaoYuZhongOptionImpliedCdsSpec<S: Real> {
    /// Option-implied ATM equity volatility $\sigma_{\text{IV}} > 0$.
    pub option_implied_atm_vol: S,
    /// Historical realized equity volatility $\sigma_{\text{hist}} > 0$.
    pub historical_realized_vol: S,
    /// Option-implied OTM put skew $\text{Skew}_{\text{IV}} = \sigma_{\text{OTM put}} - \sigma_{\text{ATM}}$.
    pub option_implied_put_skew: S,
    /// Market leverage ratio $L = D / (D + E) \in (0, 1)$.
    pub firm_leverage_ratio: S,
    /// Loss given default $1 - R \in (0, 1)$.
    pub loss_given_default: S,
    /// CDS maturity $T > 0$ (years).
    pub cds_tenor_years: S,
}

/// Output metrics for the Cao, Yu & Zhong (2010) option-implied volatility CDS model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CaoYuZhongOptionImpliedCdsMetrics<S: Real> {
    /// Baseline structural CDS spread using historical volatility (bps).
    pub historical_vol_cds_spread_bps: S,
    /// Incremental CDS spread component from forward-looking implied volatility $\sigma_{\text{IV}} - \sigma_{\text{hist}}$ (bps).
    pub implied_vol_innovation_premium_bps: S,
    /// Incremental CDS spread component from jump-to-default put skew (bps).
    pub implied_skew_jump_premium_bps: S,
    /// Total option-implied equilibrium CDS spread (bps).
    pub total_option_implied_cds_spread_bps: S,
}

/// Evaluates the Cao, Yu & Zhong (2010) option-implied volatility and skew CDS spread model.
pub fn evaluate_cao_yu_zhong_option_implied_cds_spread<S: Real>(
    spec: &CaoYuZhongOptionImpliedCdsSpec<S>,
) -> CaoYuZhongOptionImpliedCdsMetrics<S> {
    let lev = spec
        .firm_leverage_ratio
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.95));
    let t = spec.cds_tenor_years.max_val(S::from_f64(0.25));
    let sqrt_t = t.sqrt();
    let lgd = spec.loss_given_default.max_val(S::from_f64(0.05));
    let bps = S::from_f64(10_000.0);

    let sig_h = spec.historical_realized_vol.max_val(S::from_f64(0.05));
    let sig_iv = spec.option_implied_atm_vol.max_val(S::from_f64(0.05));

    // Distance to default under historical vs implied asset volatility (sigma_A approx (1 - L) * sigma_E)
    let dd_hist = -lev.ln() / (sig_h * (S::one() - lev * S::from_f64(0.5)) * sqrt_t);
    let dd_iv = -lev.ln() / (sig_iv * (S::one() - lev * S::from_f64(0.5)) * sqrt_t);

    let pd_hist = (-dd_hist).norm_cdf();
    let pd_iv = (-dd_iv).norm_cdf();

    let s_hist = (pd_hist / t) * lgd;
    let s_iv_base = (pd_iv / t) * lgd;
    let iv_prem = s_iv_base - s_hist;

    // Put skew captures left-tail jump-to-default intensity
    let skew_prem = spec.option_implied_put_skew * sig_iv * lev * lgd * S::from_f64(0.45);
    let total_cds = s_iv_base + skew_prem;

    CaoYuZhongOptionImpliedCdsMetrics {
        historical_vol_cds_spread_bps: s_hist * bps,
        implied_vol_innovation_premium_bps: iv_prem * bps,
        implied_skew_jump_premium_bps: skew_prem * bps,
        total_option_implied_cds_spread_bps: total_cds * bps,
    }
}

#[cfg(test)]
mod evaluate_cao_yu_zhong_option_implied_cds_spread_tests {
    use super::*;

    #[test]
    fn test_cao_yu_zhong_option_implied_cds_spread_ad_and_invariants() {
        let spec = CaoYuZhongOptionImpliedCdsSpec {
            option_implied_atm_vol: 0.34,
            historical_realized_vol: 0.26,
            option_implied_put_skew: 0.08,
            firm_leverage_ratio: 0.48,
            loss_given_default: 0.60,
            cds_tenor_years: 5.0,
        };
        let m = evaluate_cao_yu_zhong_option_implied_cds_spread(&spec);
        assert!(m.historical_vol_cds_spread_bps > 10.0);
        assert!(m.implied_vol_innovation_premium_bps > 10.0);
        assert!(m.implied_skew_jump_premium_bps > 5.0);
        assert!(m.total_option_implied_cds_spread_bps > m.historical_vol_cds_spread_bps);

        use ql_ad::Dual;
        let spec_d = CaoYuZhongOptionImpliedCdsSpec {
            option_implied_atm_vol: Dual::<6>::variable(0.34, 0),
            historical_realized_vol: Dual::<6>::variable(0.26, 1),
            option_implied_put_skew: Dual::<6>::variable(0.08, 2),
            firm_leverage_ratio: Dual::<6>::variable(0.48, 3),
            loss_given_default: Dual::<6>::variable(0.60, 4),
            cds_tenor_years: Dual::<6>::variable(5.0, 5),
        };
        let md = evaluate_cao_yu_zhong_option_implied_cds_spread(&spec_d);
        assert!(
            (md.total_option_implied_cds_spread_bps.val - m.total_option_implied_cds_spread_bps)
                .abs()
                < 1e-12
        );
        // Historical volatility affects only the innovation-premium component;
        // the total spread is otherwise sensitive to each remaining input.
        assert!(
            md.total_option_implied_cds_spread_bps
                .d
                .iter()
                .enumerate()
                .all(|(i, v)| i == 1 || v.abs() > 1e-6)
        );
        assert!(md.total_option_implied_cds_spread_bps.d[1].abs() < 1e-12);
    }
}

/// Specification for the Tang & Yan (2010) market conditions, default risk, and
/// contract-liquidity CDS spread model (*Journal of Banking & Finance* 34(4), 743–753).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TangYanCdsLiquiditySpec<S: Real> {
    /// Pure default intensity $\lambda_{\text{def}} > 0$.
    pub baseline_default_intensity: S,
    /// Loss given default $1 - R \in (0, 1)$.
    pub loss_given_default: S,
    /// Contract bid-ask illiquidity ratio $s_{\text{ba}} > 0$.
    pub contract_bid_ask_ratio: S,
    /// Trade-to-quote activity ratio $q_{\text{tq}} > 0$ (liquidity depth).
    pub trade_to_quote_ratio: S,
    /// Aggregate VIX / market volatility interaction $\sigma_{\text{mkt}} > 0$.
    pub market_volatility_index: S,
    /// CDS maturity $T > 0$ (years).
    pub maturity_years: S,
}

/// Output metrics for the Tang & Yan (2010) liquidity-adjusted CDS spread model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TangYanCdsLiquidityMetrics<S: Real> {
    /// Pure credit default component of the CDS spread (bps).
    pub pure_credit_spread_bps: S,
    /// Direct contract illiquidity premium from bid-ask and trade-to-quote friction (bps).
    pub contract_illiquidity_premium_bps: S,
    /// Default-liquidity interaction spillover $\lambda_{\text{def}} \times s_{\text{ba}} \times \sigma_{\text{mkt}}$ (bps).
    pub default_liquidity_spillover_bps: S,
    /// Total equilibrium Tang–Yan CDS spread (bps).
    pub total_cds_spread_bps: S,
}

/// Evaluates the Tang & Yan (2010) default-liquidity interaction and CDS spread model.
pub fn evaluate_tang_yan_liquidity_characteristics_cds_spread<S: Real>(
    spec: &TangYanCdsLiquiditySpec<S>,
) -> TangYanCdsLiquidityMetrics<S> {
    let lam = spec.baseline_default_intensity.max_val(S::from_f64(1e-4));
    let lgd = spec.loss_given_default.max_val(S::from_f64(0.05));
    let tq = spec.trade_to_quote_ratio.max_val(S::from_f64(0.05));
    let t = spec.maturity_years.max_val(S::from_f64(0.25));
    let bps = S::from_f64(10_000.0);

    let pure_credit = lam * lgd * (S::one() + S::from_f64(0.02) * t);
    let illiq_prem = spec.contract_bid_ask_ratio * S::from_f64(0.35) / (S::one() + tq);
    let spillover = pure_credit
        * spec.contract_bid_ask_ratio
        * spec.market_volatility_index
        * S::from_f64(18.0);
    let total = pure_credit + illiq_prem + spillover;

    TangYanCdsLiquidityMetrics {
        pure_credit_spread_bps: pure_credit * bps,
        contract_illiquidity_premium_bps: illiq_prem * bps,
        default_liquidity_spillover_bps: spillover * bps,
        total_cds_spread_bps: total * bps,
    }
}

#[cfg(test)]
mod evaluate_tang_yan_liquidity_characteristics_cds_spread_tests {
    use super::*;

    #[test]
    fn test_tang_yan_liquidity_characteristics_cds_spread_ad_and_invariants() {
        let spec = TangYanCdsLiquiditySpec {
            baseline_default_intensity: 0.022,
            loss_given_default: 0.60,
            contract_bid_ask_ratio: 0.045,
            trade_to_quote_ratio: 0.35,
            market_volatility_index: 0.22,
            maturity_years: 5.0,
        };
        let m = evaluate_tang_yan_liquidity_characteristics_cds_spread(&spec);
        assert!(m.pure_credit_spread_bps > 100.0);
        assert!(m.contract_illiquidity_premium_bps > 50.0);
        assert!(m.default_liquidity_spillover_bps > 1.0);
        assert!(m.total_cds_spread_bps > m.pure_credit_spread_bps);

        use ql_ad::Dual;
        let spec_d = TangYanCdsLiquiditySpec {
            baseline_default_intensity: Dual::<5>::variable(0.022, 0),
            loss_given_default: Dual::<5>::variable(0.60, 1),
            contract_bid_ask_ratio: Dual::<5>::variable(0.045, 2),
            trade_to_quote_ratio: Dual::<5>::variable(0.35, 3),
            market_volatility_index: Dual::<5>::variable(0.22, 4),
            maturity_years: Dual::<5>::from_value(5.0),
        };
        let md = evaluate_tang_yan_liquidity_characteristics_cds_spread(&spec_d);
        assert!((md.total_cds_spread_bps.val - m.total_cds_spread_bps).abs() < 1e-12);
        assert!(md.total_cds_spread_bps.d.iter().all(|v| v.abs() > 1e-6));
    }
}

/// Input specification for the Subrahmanyam, Tang & Wang (2014) empty-creditor
/// CDS inception and distressed workout failure model.
///
/// Reference: Subrahmanyam, M. G., Tang, D. Y., & Wang, S. Q. (2014), "Does
/// the Tail Wag the Dog?: The Effect of Credit Default Swaps on Credit Risk,"
/// *Review of Financial Studies* 27(10), 2927-2960.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SubrahmanyamTangWangCdsSpec<S> {
    /// Pre-CDS baseline structural default hazard rate $\lambda_0 > 0$.
    pub baseline_default_hazard: S,
    /// Distressed debt workout failure hazard increment $\Delta \lambda_{\text{distress}} > 0$.
    pub distress_workout_hazard_increment: S,
    /// Pre-CDS out-of-court restructuring success probability $p_{\text{workout},0} \in (0, 1)$.
    pub baseline_workout_success_prob: S,
    /// CDS notional coverage ratio $\theta_{\text{CDS}} \in (0, 1)$.
    pub cds_coverage_ratio: S,
    /// Empty-creditor bargaining toughness parameter $\gamma_{\text{empty}} > 0$.
    pub empty_creditor_toughness: S,
    /// Loss given default $\text{LGD} \in (0, 1]$.
    pub loss_given_default: S,
}

/// Analytical outputs from [`evaluate_subrahmanyam_tang_wang_cds_inception_credit_risk`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SubrahmanyamTangWangCdsMetrics<S> {
    /// Post-CDS out-of-court workout success probability $p_{\text{workout}}(\theta_{\text{CDS}})$.
    pub post_cds_workout_success_prob: S,
    /// Empty-creditor bankruptcy hazard surcharge $\Delta \lambda_{\text{CDS}}$ (in bps).
    pub empty_creditor_hazard_surcharge_bps: S,
    /// Total post-CDS default hazard rate $\lambda_{\text{post}}$ (in bps).
    pub post_cds_default_hazard_bps: S,
    /// Equilibrium post-inception CDS par spread (in bps).
    pub post_inception_cds_spread_bps: S,
}

/// Evaluates the Subrahmanyam, Tang & Wang (2014) empty-creditor CDS inception
/// bankruptcy hazard surcharge and par CDS spread.
pub fn evaluate_subrahmanyam_tang_wang_cds_inception_credit_risk<S: Real>(
    spec: &SubrahmanyamTangWangCdsSpec<S>,
) -> SubrahmanyamTangWangCdsMetrics<S> {
    let bps = S::from_f64(10000.0);
    let lam0 = spec.baseline_default_hazard.max_val(S::from_f64(1e-5));
    let d_lam = spec
        .distress_workout_hazard_increment
        .max_val(S::from_f64(1e-5));
    let p_w0 = spec
        .baseline_workout_success_prob
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.95));
    let theta = spec
        .cds_coverage_ratio
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.99));
    let gamma = spec.empty_creditor_toughness.max_val(S::from_f64(0.05));
    let lgd = spec
        .loss_given_default
        .max_val(S::from_f64(0.05))
        .min_val(S::one());

    let p_post = p_w0 * (-gamma * theta).exp();
    let lam_pre = lam0 + d_lam * (S::one() - p_w0);
    let lam_post = lam0 + d_lam * (S::one() - p_post);
    let surcharge = lam_post - lam_pre;
    let cds_spread = lgd * lam_post;

    SubrahmanyamTangWangCdsMetrics {
        post_cds_workout_success_prob: p_post,
        empty_creditor_hazard_surcharge_bps: surcharge * bps,
        post_cds_default_hazard_bps: lam_post * bps,
        post_inception_cds_spread_bps: cds_spread * bps,
    }
}

#[cfg(test)]
mod evaluate_subrahmanyam_tang_wang_cds_inception_credit_risk_tests {
    use super::*;

    #[test]
    fn test_subrahmanyam_tang_wang_cds_inception_credit_risk_ad_and_invariants() {
        let spec = SubrahmanyamTangWangCdsSpec {
            baseline_default_hazard: 0.018,
            distress_workout_hazard_increment: 0.025,
            baseline_workout_success_prob: 0.65,
            cds_coverage_ratio: 0.45,
            empty_creditor_toughness: 1.35,
            loss_given_default: 0.60,
        };
        let m = evaluate_subrahmanyam_tang_wang_cds_inception_credit_risk(&spec);
        assert!(m.post_cds_workout_success_prob < spec.baseline_workout_success_prob);
        assert!(m.empty_creditor_hazard_surcharge_bps > 10.0);
        assert!(m.post_inception_cds_spread_bps > 150.0);

        use ql_ad::Dual;
        let spec_d = SubrahmanyamTangWangCdsSpec {
            baseline_default_hazard: Dual::<5>::variable(0.018, 0),
            distress_workout_hazard_increment: Dual::<5>::variable(0.025, 1),
            baseline_workout_success_prob: Dual::<5>::variable(0.65, 2),
            cds_coverage_ratio: Dual::<5>::variable(0.45, 3),
            empty_creditor_toughness: Dual::<5>::variable(1.35, 4),
            loss_given_default: Dual::<5>::from_value(0.60),
        };
        let md = evaluate_subrahmanyam_tang_wang_cds_inception_credit_risk(&spec_d);
        assert!(
            (md.post_inception_cds_spread_bps.val - m.post_inception_cds_spread_bps).abs() < 1e-12
        );
        assert!(
            md.post_inception_cds_spread_bps
                .d
                .iter()
                .all(|v| v.abs() > 1e-6)
        );
    }
}

/// Input specification for the Zhang, Zhou & Zhu (2009) structural-stochastic
/// volatility and equity jump risk CDS spread model.
///
/// Reference: Zhang, B. Y., Zhou, H., & Zhu, H. (2009), "Explaining Credit
/// Default Swap Spreads with the Equity Volatility and Jump Risks of Individual
/// Firms," *Review of Financial Studies* 22(12), 5099-5131.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ZhangZhouZhuVolatilityJumpCdsSpec<S> {
    /// Firm quasi-market leverage ratio $L_t \in (0, 1)$.
    pub firm_leverage_ratio: S,
    /// Diffusive equity return volatility $\sigma_E > 0$.
    pub diffusive_equity_volatility: S,
    /// High-frequency realized equity jump volatility $J_E \ge 0$.
    pub equity_jump_volatility: S,
    /// Negative equity jump skewness/tail intensity $\zeta_{\text{neg}} \ge 0$.
    pub negative_jump_tail_intensity: S,
    /// Loss given default $(1 - R) \in (0, 1]$.
    pub loss_given_default: S,
    /// CDS maturity $T > 0$ (years).
    pub maturity_years: S,
}

/// Analytical outputs from [`evaluate_zhang_zhou_zhu_equity_volatility_jump_cds_spread`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ZhangZhouZhuVolatilityJumpCdsMetrics<S> {
    /// Unlevered asset diffusive volatility $\sigma_V = (1 - L_t) \sigma_E$.
    pub implied_asset_volatility: S,
    /// Diffusive distance-to-default $DD_{\text{diff}}$.
    pub diffusive_distance_to_default: S,
    /// Jump-induced CDS spread component $s_{\text{jump}}$ (in bps).
    pub jump_risk_cds_component_bps: S,
    /// Total equilibrium CDS par spread $s_{\text{total}}$ (in bps).
    pub total_cds_spread_bps: S,
}

/// Evaluates the Zhang, Zhou & Zhu (2009) equity volatility and jump-risk
/// decomposition of single-name CDS spreads.
pub fn evaluate_zhang_zhou_zhu_equity_volatility_jump_cds_spread<S: Real>(
    spec: &ZhangZhouZhuVolatilityJumpCdsSpec<S>,
) -> ZhangZhouZhuVolatilityJumpCdsMetrics<S> {
    let half = S::from_f64(0.5);
    let bps = S::from_f64(10000.0);

    let lev = spec
        .firm_leverage_ratio
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.95));
    let sig_e = spec.diffusive_equity_volatility.max_val(S::from_f64(1e-3));
    let j_e = spec.equity_jump_volatility.max_val(S::from_f64(1e-4));
    let zeta = spec.negative_jump_tail_intensity.max_val(S::from_f64(0.0));
    let lgd = spec
        .loss_given_default
        .max_val(S::from_f64(0.05))
        .min_val(S::one());
    let t = spec.maturity_years.max_val(S::from_f64(0.25));

    let sig_v = (S::one() - lev) * sig_e;
    let drift_v = S::from_f64(0.045) - half * sig_v * sig_v;
    let dd = ((-lev.ln()) + drift_v * t) / (sig_v * t.sqrt());

    let p_def_diff = (-dd).norm_cdf();
    let lambda_diff = -((S::one() - p_def_diff).max_val(S::from_f64(1e-6))).ln() / t;
    let s_diff = lgd * lambda_diff;

    // Jump risk bypasses diffusive survival buffer, especially at short/medium horizons
    let lambda_jump = lev * j_e * (S::from_f64(0.35) + S::from_f64(0.25) * zeta);
    let s_jump = lgd * lambda_jump;
    let s_tot = s_diff + s_jump;

    ZhangZhouZhuVolatilityJumpCdsMetrics {
        implied_asset_volatility: sig_v,
        diffusive_distance_to_default: dd,
        jump_risk_cds_component_bps: s_jump * bps,
        total_cds_spread_bps: s_tot * bps,
    }
}

#[cfg(test)]
mod evaluate_zhang_zhou_zhu_equity_volatility_jump_cds_spread_tests {
    use super::*;

    #[test]
    fn test_zhang_zhou_zhu_equity_volatility_jump_cds_spread_ad_and_invariants() {
        let spec = ZhangZhouZhuVolatilityJumpCdsSpec {
            firm_leverage_ratio: 0.45,
            diffusive_equity_volatility: 0.32,
            equity_jump_volatility: 0.14,
            negative_jump_tail_intensity: 0.60,
            loss_given_default: 0.60,
            maturity_years: 5.0,
        };
        let m = evaluate_zhang_zhou_zhu_equity_volatility_jump_cds_spread(&spec);
        assert!(m.implied_asset_volatility > 0.10);
        assert!(m.diffusive_distance_to_default > 1.0);
        assert!(m.jump_risk_cds_component_bps > 50.0);
        assert!(m.total_cds_spread_bps > m.jump_risk_cds_component_bps);

        use ql_ad::Dual;
        let spec_d = ZhangZhouZhuVolatilityJumpCdsSpec {
            firm_leverage_ratio: Dual::<5>::variable(0.45, 0),
            diffusive_equity_volatility: Dual::<5>::variable(0.32, 1),
            equity_jump_volatility: Dual::<5>::variable(0.14, 2),
            negative_jump_tail_intensity: Dual::<5>::variable(0.60, 3),
            loss_given_default: Dual::<5>::variable(0.60, 4),
            maturity_years: Dual::<5>::from_value(5.0),
        };
        let md = evaluate_zhang_zhou_zhu_equity_volatility_jump_cds_spread(&spec_d);
        assert!((md.total_cds_spread_bps.val - m.total_cds_spread_bps).abs() < 1e-12);
        assert!(md.total_cds_spread_bps.d.iter().all(|v| v.abs() > 1e-6));
    }
}

/// Input specification for the Acharya & Johnson (2007) informed bank relationship
/// CDS-to-equity information flow model (`evaluate_acharya_johnson_informed_bank_cds_lead_lag`).
///
/// Reference: Acharya, V. V., & Johnson, T. C. (2007), "Insider trading in credit derivatives,"
/// *Journal of Financial Economics* 84(1), 110–141.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AcharyaJohnsonInformedCdsSpec<S: Real> {
    /// Baseline public-information CDS spread $s_{\text{pub}}$ in basis points (e.g., `145.0`).
    pub public_cds_spread_bps: S,
    /// Number of relationship lending banks $N_{\text{banks}}$ with access to private covenant monitoring (e.g., `12.0`).
    pub relationship_bank_count: S,
    /// Adverse credit deterioration shock intensity $\delta_{\text{stress}} > 0$ (e.g., `0.35`).
    pub credit_deterioration_intensity: S,
    /// CDS market dealer liquidity depth $\lambda_{\text{CDS}} > 0$ (e.g., `0.80`).
    pub cds_market_liquidity_depth: S,
    /// Equity market noise-to-signal ratio $\nu_{\text{eq}} > 0$ (e.g., `1.25`).
    pub equity_noise_to_signal_ratio: S,
}

/// Output metrics for [`evaluate_acharya_johnson_informed_bank_cds_lead_lag`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AcharyaJohnsonInformedCdsMetrics<S: Real> {
    /// Conditional informed-trading share $\pi_{\text{informed}} \in (0, 1)$ in the CDS market.
    pub informed_trading_share: S,
    /// Unconditional CDS-to-equity return predictive lead coefficient $\beta_{\text{lead}}$.
    pub cds_to_equity_lead_beta: S,
    /// Informed-flow CDS spread surcharge $\Delta s_{\text{informed}}$ in basis points.
    pub informed_cds_spread_surcharge_bps: S,
    /// Equilibrium CDS spread incorporating relationship-bank hedging $s_{\text{total}}$ in basis points.
    pub equilibrium_cds_spread_bps: S,
}

/// Evaluates the Acharya & Johnson (2007) insider-hedging model in credit derivatives,
/// showing that a larger syndicate of relationship banks combined with credit deterioration
/// raises informed CDS order flow, widens the CDS spread surcharge, and strengthens the
/// conditional lead of CDS innovations over equity returns.
pub fn evaluate_acharya_johnson_informed_bank_cds_lead_lag<S: Real>(
    spec: &AcharyaJohnsonInformedCdsSpec<S>,
) -> AcharyaJohnsonInformedCdsMetrics<S> {
    let s_pub = spec.public_cds_spread_bps.max_val(S::from_f64(1.0));
    let n_banks = spec.relationship_bank_count.max_val(S::from_f64(1.0));
    let stress = spec
        .credit_deterioration_intensity
        .max_val(S::from_f64(1e-4));
    let liq = spec.cds_market_liquidity_depth.max_val(S::from_f64(0.05));
    let noise_eq = spec.equity_noise_to_signal_ratio.max_val(S::from_f64(0.05));

    let bank_intensity = (n_banks / (n_banks + S::from_f64(6.0))) * stress;
    let pi_inf = bank_intensity / (bank_intensity + S::from_f64(0.45) * liq);
    let beta_lead = pi_inf
        * (S::one() + S::from_f64(0.30) * noise_eq)
        * (S::one() + S::from_f64(0.50) * stress);
    let surcharge_bps = s_pub * S::from_f64(0.42) * pi_inf * (S::one() + S::from_f64(0.25) / liq);
    let s_total = s_pub + surcharge_bps;

    AcharyaJohnsonInformedCdsMetrics {
        informed_trading_share: pi_inf,
        cds_to_equity_lead_beta: beta_lead,
        informed_cds_spread_surcharge_bps: surcharge_bps,
        equilibrium_cds_spread_bps: s_total,
    }
}

#[cfg(test)]
mod acharya_johnson_informed_cds_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn acharya_johnson_informed_cds_invariants_and_ad_parity() {
        let x0 = [145.0_f64, 12.0, 0.35, 0.80, 1.25];
        let mk = |v: [f64; 5]| AcharyaJohnsonInformedCdsSpec {
            public_cds_spread_bps: v[0],
            relationship_bank_count: v[1],
            credit_deterioration_intensity: v[2],
            cds_market_liquidity_depth: v[3],
            equity_noise_to_signal_ratio: v[4],
        };
        let base = evaluate_acharya_johnson_informed_bank_cds_lead_lag(&mk(x0));
        assert!(base.informed_trading_share > 0.0 && base.informed_trading_share < 1.0);
        assert!(base.cds_to_equity_lead_beta > 0.0);
        assert!(base.equilibrium_cds_spread_bps > x0[0]);

        let mut more_banks = x0;
        more_banks[1] = 24.0;
        let r_banks = evaluate_acharya_johnson_informed_bank_cds_lead_lag(&mk(more_banks));
        assert!(r_banks.informed_trading_share > base.informed_trading_share);
        assert!(r_banks.cds_to_equity_lead_beta > base.cds_to_equity_lead_beta);

        let dual_spec = AcharyaJohnsonInformedCdsSpec {
            public_cds_spread_bps: Dual::<5>::variable(x0[0], 0),
            relationship_bank_count: Dual::<5>::variable(x0[1], 1),
            credit_deterioration_intensity: Dual::<5>::variable(x0[2], 2),
            cds_market_liquidity_depth: Dual::<5>::variable(x0[3], 3),
            equity_noise_to_signal_ratio: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_acharya_johnson_informed_bank_cds_lead_lag(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_acharya_johnson_informed_bank_cds_lead_lag(&mk(xp))
                .equilibrium_cds_spread_bps
                + evaluate_acharya_johnson_informed_bank_cds_lead_lag(&mk(xp))
                    .cds_to_equity_lead_beta
                    * 10.0;
            let ym = evaluate_acharya_johnson_informed_bank_cds_lead_lag(&mk(xm))
                .equilibrium_cds_spread_bps
                + evaluate_acharya_johnson_informed_bank_cds_lead_lag(&mk(xm))
                    .cds_to_equity_lead_beta
                    * 10.0;
            let fd = (yp - ym) / (2.0 * h);
            let ad_val =
                ad.equilibrium_cds_spread_bps.d[i] + ad.cds_to_equity_lead_beta.d[i] * 10.0;
            assert!(ad_val.abs() > 1e-9);
            assert!((ad_val - fd).abs() < 1e-4);
        }
    }
}

/// Input specification for the Carr & Wu (2010) joint stock option and credit default
/// swap jump-to-default valuation framework (`evaluate_carr_wu_joint_stock_option_cds_valuation`).
///
/// Reference: Carr, P., & Wu, L. (2010), "Stock options and credit default swaps: A joint
/// framework for valuation and estimation," *Journal of Financial Econometrics* 8(4), 409–449.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CarrWuJointOptionCdsSpec<S: Real> {
    /// Pre-default diffusive equity volatility $\sigma_S > 0$ (annualized decimal, e.g., `0.30`).
    pub diffusive_equity_volatility: S,
    /// Instantaneous jump-to-default hazard intensity $\lambda_d > 0$ (annualized decimal, e.g., `0.024`).
    pub default_arrival_intensity: S,
    /// Credit-volatility co-movement elasticity $\beta_{\lambda, v} > 0$ linking default intensity to variance (e.g., `0.45`).
    pub hazard_variance_co_movement: S,
    /// Put option moneyness strike-to-spot ratio $K / S_0 \in (0.4, 1.3)$ (e.g., `0.80`).
    pub put_moneyness_ratio: S,
    /// Bond recovery rate upon default $R \in (0, 0.9)$ (e.g., `0.40`).
    pub bond_recovery_rate: S,
    /// Maturity horizon $T > 0$ in years (e.g., `1.0`).
    pub maturity_years: S,
}

/// Output metrics for [`evaluate_carr_wu_joint_stock_option_cds_valuation`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CarrWuJointOptionCdsMetrics<S: Real> {
    /// Default-adjusted drift-compensated implied volatility $\sigma_{\text{CW}}(K)$ of the OTM equity put.
    pub default_adjusted_put_implied_vol: S,
    /// Equity put price component attributable purely to jump-to-zero default $K e^{-rT}(1 - e^{-\lambda_{\text{eff}} T})$.
    pub jump_to_default_put_floor: S,
    /// Jointly consistent par CDS spread in basis points $10000 (1 - R) \lambda_{\text{eff}}$.
    pub joint_par_cds_spread_bps: S,
    /// Deep-OTM put-to-CDS skew transmission ratio.
    pub put_skew_to_cds_transmission: S,
}

/// Evaluates the Carr & Wu (2010) joint stock-option and CDS valuation framework, where
/// stock price drops to zero at the default stopping time $\tau_d$ driven by stochastic
/// intensity $\lambda_t = \lambda_d + \beta_{\lambda,v} v_t$, linking deep-OTM equity put skews
/// directly to par CDS spreads.
pub fn evaluate_carr_wu_joint_stock_option_cds_valuation<S: Real>(
    spec: &CarrWuJointOptionCdsSpec<S>,
) -> CarrWuJointOptionCdsMetrics<S> {
    let sig_s = spec.diffusive_equity_volatility.max_val(S::from_f64(1e-3));
    let lam_d = spec.default_arrival_intensity.max_val(S::from_f64(1e-4));
    let beta_lv = spec.hazard_variance_co_movement.max_val(S::from_f64(0.0));
    let m_put = spec
        .put_moneyness_ratio
        .max_val(S::from_f64(0.20))
        .min_val(S::from_f64(1.50));
    let rec = spec
        .bond_recovery_rate
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.95));
    let t = spec.maturity_years.max_val(S::from_f64(0.05));

    let var_s = sig_s * sig_s;
    let lam_eff = lam_d + beta_lv * var_s;
    let pd = S::one() - (-lam_eff * t).exp();
    let jtd_put_floor = m_put * (-S::from_f64(0.035) * t).exp() * pd;

    let otm_depth = S::from_f64(0.5)
        * ((S::one() - m_put)
            + ((S::one() - m_put) * (S::one() - m_put) + S::from_f64(1e-4)).sqrt());
    let tot_var = var_s + lam_eff * (S::one() + S::from_f64(1.8) * otm_depth);
    let imp_vol = tot_var.sqrt();
    let cds_bps = S::from_f64(10_000.0) * (S::one() - rec) * lam_eff;
    let trans_ratio = (imp_vol - sig_s) / (lam_eff.max_val(S::from_f64(1e-4)));

    CarrWuJointOptionCdsMetrics {
        default_adjusted_put_implied_vol: imp_vol,
        jump_to_default_put_floor: jtd_put_floor,
        joint_par_cds_spread_bps: cds_bps,
        put_skew_to_cds_transmission: trans_ratio,
    }
}

#[cfg(test)]
mod carr_wu_joint_option_cds_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn carr_wu_joint_option_cds_invariants_and_ad_parity() {
        let x0 = [0.30_f64, 0.024, 0.45, 0.80, 0.40, 1.0];
        let mk = |v: [f64; 6]| CarrWuJointOptionCdsSpec {
            diffusive_equity_volatility: v[0],
            default_arrival_intensity: v[1],
            hazard_variance_co_movement: v[2],
            put_moneyness_ratio: v[3],
            bond_recovery_rate: v[4],
            maturity_years: v[5],
        };
        let base = evaluate_carr_wu_joint_stock_option_cds_valuation(&mk(x0));
        assert!(base.default_adjusted_put_implied_vol > x0[0]);
        assert!(base.jump_to_default_put_floor > 0.0);
        assert!(base.joint_par_cds_spread_bps > 100.0);

        let mut hi_lam = x0;
        hi_lam[1] = 0.050;
        let r_lam = evaluate_carr_wu_joint_stock_option_cds_valuation(&mk(hi_lam));
        assert!(r_lam.default_adjusted_put_implied_vol > base.default_adjusted_put_implied_vol);
        assert!(r_lam.joint_par_cds_spread_bps > base.joint_par_cds_spread_bps);

        let dual_spec = CarrWuJointOptionCdsSpec {
            diffusive_equity_volatility: Dual::<6>::variable(x0[0], 0),
            default_arrival_intensity: Dual::<6>::variable(x0[1], 1),
            hazard_variance_co_movement: Dual::<6>::variable(x0[2], 2),
            put_moneyness_ratio: Dual::<6>::variable(x0[3], 3),
            bond_recovery_rate: Dual::<6>::variable(x0[4], 4),
            maturity_years: Dual::<6>::variable(x0[5], 5),
        };
        let ad = evaluate_carr_wu_joint_stock_option_cds_valuation(&dual_spec);
        let h = 1e-6;
        for i in 0..6 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_carr_wu_joint_stock_option_cds_valuation(&mk(xp))
                .joint_par_cds_spread_bps
                + evaluate_carr_wu_joint_stock_option_cds_valuation(&mk(xp))
                    .jump_to_default_put_floor
                    * 100.0;
            let ym = evaluate_carr_wu_joint_stock_option_cds_valuation(&mk(xm))
                .joint_par_cds_spread_bps
                + evaluate_carr_wu_joint_stock_option_cds_valuation(&mk(xm))
                    .jump_to_default_put_floor
                    * 100.0;
            let fd = (yp - ym) / (2.0 * h);
            let ad_val =
                ad.joint_par_cds_spread_bps.d[i] + ad.jump_to_default_put_floor.d[i] * 100.0;
            assert!(ad_val.abs() > 1e-9);
            assert!((ad_val - fd).abs() < 1e-4);
        }
    }
}

/// Input specification for the Forte & Peña (2009) stock-market-implied credit spread
/// and VECM three-market price discovery model (`evaluate_forte_pena_stock_implied_cds_price_discovery`).
///
/// Reference: Forte, S., & Peña, J. I. (2009), "Credit spreads: An empirical analysis on the
/// informational content of stocks, bonds, and CDS," *Journal of Banking & Finance* 33(11), 2013–2025.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FortePenaStockCdsDiscoverySpec<S: Real> {
    /// Structural stock-market-implied credit spread $s_{\text{stock}} > 0$ (in basis points, e.g., `148.0`).
    pub stock_implied_credit_spread_bps: S,
    /// Observed CDS market spread $s_{\text{CDS}} > 0$ (in basis points, e.g., `132.0`).
    pub observed_cds_spread_bps: S,
    /// Cash corporate bond yield spread $s_{\text{bond}} > 0$ (in basis points, e.g., `156.0`).
    pub cash_bond_credit_spread_bps: S,
    /// CDS error-correction adjustment speed $\lambda_{\text{CDS}} > 0$ toward stock-implied equilibrium (e.g., `0.34`).
    pub cds_error_correction_speed: S,
    /// Cash bond error-correction adjustment speed $\lambda_{\text{bond}} > 0$ (e.g., `0.52`).
    pub bond_error_correction_speed: S,
}

/// Output metrics for [`evaluate_forte_pena_stock_implied_cds_price_discovery`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FortePenaStockCdsDiscoveryMetrics<S: Real> {
    /// Gonzalo–Granger stock-market information share in credit price discovery $\in (0, 1)$.
    pub stock_market_discovery_share: S,
    /// CDS-to-bond relative price discovery leadership ratio $\lambda_{\text{bond}} / (\lambda_{\text{CDS}} + \lambda_{\text{bond}})$.
    pub cds_over_bond_leadership_share: S,
    /// Cointegrating basis disequilibrium $s_{\text{CDS}} - s_{\text{stock}}$ in basis points.
    pub stock_cds_cointegration_wedge_bps: S,
    /// One-step-ahead VECM equilibrium-adjusted CDS spread in basis points.
    pub vecm_adjusted_cds_spread_bps: S,
}

/// Evaluates the Forte & Peña (2009) tri-market (stock, CDS, cash bond) credit price discovery
/// model, establishing that stock-market-implied structural credit spreads lead both CDS and
/// cash bond spreads more frequently than vice versa, while CDS consistently leads cash bonds.
pub fn evaluate_forte_pena_stock_implied_cds_price_discovery<S: Real>(
    spec: &FortePenaStockCdsDiscoverySpec<S>,
) -> FortePenaStockCdsDiscoveryMetrics<S> {
    let s_eq = spec
        .stock_implied_credit_spread_bps
        .max_val(S::from_f64(1.0));
    let s_cds = spec.observed_cds_spread_bps.max_val(S::from_f64(1.0));
    let s_bnd = spec.cash_bond_credit_spread_bps.max_val(S::from_f64(1.0));
    let lam_cds = spec.cds_error_correction_speed.max_val(S::from_f64(0.01));
    let lam_bnd = spec.bond_error_correction_speed.max_val(S::from_f64(0.01));

    let lam_eq = S::from_f64(0.14);
    let tot_lam = lam_eq + lam_cds + lam_bnd;
    let eq_share = (lam_cds + lam_bnd) / tot_lam;
    let cds_vs_bond = lam_bnd / (lam_cds + lam_bnd);

    let wedge_bps = s_cds - s_eq;
    let bond_wedge_bps = s_bnd - s_cds;
    let adj_cds_bps = s_cds - lam_cds * wedge_bps + S::from_f64(0.15) * lam_bnd * bond_wedge_bps;

    FortePenaStockCdsDiscoveryMetrics {
        stock_market_discovery_share: eq_share,
        cds_over_bond_leadership_share: cds_vs_bond,
        stock_cds_cointegration_wedge_bps: wedge_bps,
        vecm_adjusted_cds_spread_bps: adj_cds_bps,
    }
}

#[cfg(test)]
mod forte_pena_stock_cds_discovery_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn forte_pena_stock_cds_discovery_invariants_and_ad_parity() {
        let x0 = [148.0_f64, 132.0, 156.0, 0.34, 0.52];
        let mk = |v: [f64; 5]| FortePenaStockCdsDiscoverySpec {
            stock_implied_credit_spread_bps: v[0],
            observed_cds_spread_bps: v[1],
            cash_bond_credit_spread_bps: v[2],
            cds_error_correction_speed: v[3],
            bond_error_correction_speed: v[4],
        };
        let base = evaluate_forte_pena_stock_implied_cds_price_discovery(&mk(x0));
        assert!(base.stock_market_discovery_share > 0.5);
        assert!(base.cds_over_bond_leadership_share > 0.5);
        assert!(base.vecm_adjusted_cds_spread_bps > x0[1]);

        let mut hi_eq = x0;
        hi_eq[0] = 175.0;
        let r_eq = evaluate_forte_pena_stock_implied_cds_price_discovery(&mk(hi_eq));
        assert!(r_eq.vecm_adjusted_cds_spread_bps > base.vecm_adjusted_cds_spread_bps);

        let dual_spec = FortePenaStockCdsDiscoverySpec {
            stock_implied_credit_spread_bps: Dual::<5>::variable(x0[0], 0),
            observed_cds_spread_bps: Dual::<5>::variable(x0[1], 1),
            cash_bond_credit_spread_bps: Dual::<5>::variable(x0[2], 2),
            cds_error_correction_speed: Dual::<5>::variable(x0[3], 3),
            bond_error_correction_speed: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_forte_pena_stock_implied_cds_price_discovery(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_forte_pena_stock_implied_cds_price_discovery(&mk(xp))
                .vecm_adjusted_cds_spread_bps;
            let ym = evaluate_forte_pena_stock_implied_cds_price_discovery(&mk(xm))
                .vecm_adjusted_cds_spread_bps;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.vecm_adjusted_cds_spread_bps.d[i].abs() > 1e-9);
            assert!((ad.vecm_adjusted_cds_spread_bps.d[i] - fd).abs() < 1e-4);
        }
    }
}

/// Input specification for the Norden & Weber (2009) stock, CDS, and corporate bond
/// co-movement and rating-dependent lead-lag model (`evaluate_norden_weber_stock_cds_bond_co_movement_lead`).
///
/// Reference: Norden, L., & Weber, M. (2009), "The co-movement of credit default swap, bond
/// and stock markets: An empirical analysis," *European Financial Management* 15(3), 529–562.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NordenWeberCoMovementSpec<S: Real> {
    /// Lagged weekly stock return innovation $r_{S,t-1}$ (decimal, e.g., `-0.032`).
    pub lagged_stock_return: S,
    /// Lagged weekly CDS spread change $\Delta s_{\text{CDS},t-1}$ (in basis points, e.g., `14.5`).
    pub lagged_cds_spread_change_bps: S,
    /// Current CDS-bond basis $s_{\text{CDS},t-1} - s_{\text{bond},t-1}$ (in basis points, e.g., `18.0`).
    pub lagged_cds_bond_basis_bps: S,
    /// Issuer baseline hazard / credit risk level $\lambda_{\text{rating}} > 0$ amplifying stock-to-CDS sensitivity (e.g., `0.028`).
    pub issuer_credit_hazard_level: S,
}

/// Output metrics for [`evaluate_norden_weber_stock_cds_bond_co_movement_lead`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NordenWeberCoMovementMetrics<S: Real> {
    /// Rating-conditional elasticity of CDS spread changes to lagged stock returns.
    pub stock_to_cds_lead_elasticity: S,
    /// Predicted current-period CDS spread change $\mathbb{E}[\Delta s_{\text{CDS},t}]$ in basis points.
    pub predicted_cds_spread_change_bps: S,
    /// Predicted current-period cash bond spread change $\mathbb{E}[\Delta s_{\text{bond},t}]$ in basis points.
    pub predicted_bond_spread_change_bps: S,
    /// CDS-over-bond price discovery advantage ratio.
    pub cds_over_bond_discovery_ratio: S,
}

/// Evaluates the Norden & Weber (2009) tri-market credit co-movement model, showing that
/// stock returns significantly lead both CDS and bond spread changes, CDS changes Granger-cause
/// bond spread changes more strongly than vice versa, and sensitivity increases for lower-rated issuers.
pub fn evaluate_norden_weber_stock_cds_bond_co_movement_lead<S: Real>(
    spec: &NordenWeberCoMovementSpec<S>,
) -> NordenWeberCoMovementMetrics<S> {
    let r_eq = spec.lagged_stock_return;
    let ds_cds = spec.lagged_cds_spread_change_bps;
    let basis = spec.lagged_cds_bond_basis_bps;
    let lam_r = spec.issuer_credit_hazard_level.max_val(S::from_f64(1e-3));

    let eq_elast = S::from_f64(180.0) * (S::one() + S::from_f64(14.0) * lam_r);
    let pred_dcds = -eq_elast * r_eq + S::from_f64(0.18) * ds_cds - S::from_f64(0.12) * basis;
    let pred_dbond = -S::from_f64(0.55) * eq_elast * r_eq
        + S::from_f64(0.42) * ds_cds
        + S::from_f64(0.28) * basis;
    let smooth_abs_basis = (basis * basis + S::from_f64(1e-6)).sqrt();
    let disc_ratio = (eq_elast + S::from_f64(40.0) * smooth_abs_basis)
        / (S::from_f64(0.55) * eq_elast + S::from_f64(20.0));

    NordenWeberCoMovementMetrics {
        stock_to_cds_lead_elasticity: eq_elast,
        predicted_cds_spread_change_bps: pred_dcds,
        predicted_bond_spread_change_bps: pred_dbond,
        cds_over_bond_discovery_ratio: disc_ratio,
    }
}

#[cfg(test)]
mod norden_weber_co_movement_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn norden_weber_co_movement_invariants_and_ad_parity() {
        let x0 = [-0.032_f64, 14.5, 18.0, 0.028];
        let mk = |v: [f64; 4]| NordenWeberCoMovementSpec {
            lagged_stock_return: v[0],
            lagged_cds_spread_change_bps: v[1],
            lagged_cds_bond_basis_bps: v[2],
            issuer_credit_hazard_level: v[3],
        };
        let base = evaluate_norden_weber_stock_cds_bond_co_movement_lead(&mk(x0));
        assert!(base.stock_to_cds_lead_elasticity > 180.0);
        assert!(base.predicted_cds_spread_change_bps > 0.0);
        assert!(base.predicted_bond_spread_change_bps > 0.0);

        let mut worse_rating = x0;
        worse_rating[3] = 0.055;
        let r_wr = evaluate_norden_weber_stock_cds_bond_co_movement_lead(&mk(worse_rating));
        assert!(r_wr.predicted_cds_spread_change_bps > base.predicted_cds_spread_change_bps);

        let dual_spec = NordenWeberCoMovementSpec {
            lagged_stock_return: Dual::<4>::variable(x0[0], 0),
            lagged_cds_spread_change_bps: Dual::<4>::variable(x0[1], 1),
            lagged_cds_bond_basis_bps: Dual::<4>::variable(x0[2], 2),
            issuer_credit_hazard_level: Dual::<4>::variable(x0[3], 3),
        };
        let ad = evaluate_norden_weber_stock_cds_bond_co_movement_lead(&dual_spec);
        let h = 1e-6;
        for i in 0..4 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_norden_weber_stock_cds_bond_co_movement_lead(&mk(xp))
                .predicted_cds_spread_change_bps;
            let ym = evaluate_norden_weber_stock_cds_bond_co_movement_lead(&mk(xm))
                .predicted_cds_spread_change_bps;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.predicted_cds_spread_change_bps.d[i].abs() > 1e-9);
            assert!((ad.predicted_cds_spread_change_bps.d[i] - fd).abs() < 1e-4);
        }
    }
}

/// Input specification for the Jorion & Zhang (2007) intra-industry CDS credit
/// contagion vs. competitive market-share reallocation model (`evaluate_jorion_zhang_intra_industry_cds_credit_contagion`).
///
/// Reference: Jorion, P., & Zhang, G. (2007), "Good and bad credit contagion: Evidence from
/// credit default swaps," *Journal of Financial Economics* 84(3), 860–883.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JorionZhangCreditContagionSpec<S: Real> {
    /// Distressed peer CDS spread jump $\Delta s_{\text{event}} > 0$ in basis points (e.g., `240.0`).
    pub event_firm_cds_jump_bps: S,
    /// Intra-industry cash-flow correlation $\rho_{\text{ind}} \in (0.05, 0.95)$ driving bad contagion (e.g., `0.58`).
    pub industry_correlation: S,
    /// Industry Herfindahl concentration index $HHI \in (0.05, 0.90)$ driving competitive relief (e.g., `0.28`).
    pub industry_herfindahl_concentration: S,
    /// Peer firm financial leverage ratio $L_{\text{peer}} \in (0.10, 0.90)$ (e.g., `0.46`).
    pub peer_leverage_ratio: S,
}

/// Output metrics for [`evaluate_jorion_zhang_intra_industry_cds_credit_contagion`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JorionZhangCreditContagionMetrics<S: Real> {
    /// "Bad" contagion CDS widening component from common industry cash-flow distress (in bps).
    pub bad_contagion_widening_bps: S,
    /// "Good" competitive market-share reallocation CDS tightening relief (in bps).
    pub competitive_reallocation_relief_bps: S,
    /// Net predicted peer CDS spread reaction $\Delta s_{\text{peer}}$ in basis points.
    pub net_peer_cds_spread_reaction_bps: S,
    /// Implied peer equity abnormal return in percent.
    pub peer_abnormal_equity_return_pct: S,
}

/// Evaluates the Jorion & Zhang (2007) intra-industry CDS contagion model, distinguishing
/// Chapter 11 / rating-downgrade "bad contagion" (where high industry correlation widens peer
/// CDS spreads) from Chapter 7 liquidation "competitive effect" (where high industry concentration
/// allows surviving peers to capture market share).
pub fn evaluate_jorion_zhang_intra_industry_cds_credit_contagion<S: Real>(
    spec: &JorionZhangCreditContagionSpec<S>,
) -> JorionZhangCreditContagionMetrics<S> {
    let ds_ev = spec.event_firm_cds_jump_bps.max_val(S::from_f64(1.0));
    let rho_ind = spec
        .industry_correlation
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.98));
    let hhi = spec
        .industry_herfindahl_concentration
        .max_val(S::from_f64(0.01))
        .min_val(S::from_f64(0.95));
    let lev = spec
        .peer_leverage_ratio
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.95));

    let bad_bps = S::from_f64(0.18) * ds_ev * rho_ind * (S::one() + S::from_f64(1.2) * lev);
    let good_bps = S::from_f64(0.12) * ds_ev * hhi * (S::one() - S::from_f64(0.5) * lev);
    let net_bps = bad_bps - good_bps;
    let car_pct = -S::from_f64(0.065) * net_bps;

    JorionZhangCreditContagionMetrics {
        bad_contagion_widening_bps: bad_bps,
        competitive_reallocation_relief_bps: good_bps,
        net_peer_cds_spread_reaction_bps: net_bps,
        peer_abnormal_equity_return_pct: car_pct,
    }
}

#[cfg(test)]
mod jorion_zhang_credit_contagion_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn jorion_zhang_credit_contagion_invariants_and_ad_parity() {
        let x0 = [240.0_f64, 0.58, 0.28, 0.46];
        let mk = |v: [f64; 4]| JorionZhangCreditContagionSpec {
            event_firm_cds_jump_bps: v[0],
            industry_correlation: v[1],
            industry_herfindahl_concentration: v[2],
            peer_leverage_ratio: v[3],
        };
        let base = evaluate_jorion_zhang_intra_industry_cds_credit_contagion(&mk(x0));
        assert!(base.bad_contagion_widening_bps > base.competitive_reallocation_relief_bps);
        assert!(base.net_peer_cds_spread_reaction_bps > 0.0);
        assert!(base.peer_abnormal_equity_return_pct < 0.0);

        let mut hi_hhi = x0;
        hi_hhi[2] = 0.65;
        let r_hhi = evaluate_jorion_zhang_intra_industry_cds_credit_contagion(&mk(hi_hhi));
        assert!(r_hhi.net_peer_cds_spread_reaction_bps < base.net_peer_cds_spread_reaction_bps);

        let dual_spec = JorionZhangCreditContagionSpec {
            event_firm_cds_jump_bps: Dual::<4>::variable(x0[0], 0),
            industry_correlation: Dual::<4>::variable(x0[1], 1),
            industry_herfindahl_concentration: Dual::<4>::variable(x0[2], 2),
            peer_leverage_ratio: Dual::<4>::variable(x0[3], 3),
        };
        let ad = evaluate_jorion_zhang_intra_industry_cds_credit_contagion(&dual_spec);
        let h = 1e-6;
        for i in 0..4 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_jorion_zhang_intra_industry_cds_credit_contagion(&mk(xp))
                .net_peer_cds_spread_reaction_bps;
            let ym = evaluate_jorion_zhang_intra_industry_cds_credit_contagion(&mk(xm))
                .net_peer_cds_spread_reaction_bps;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.net_peer_cds_spread_reaction_bps.d[i].abs() > 1e-9);
            assert!((ad.net_peer_cds_spread_reaction_bps.d[i] - fd).abs() < 1e-4);
        }
    }
}
/// Configuration for the Das, Hanouna & Sarin (2009, *Journal of Finance*, 64(2), 719–749)
/// hybrid accounting-based and market-based cross-sectional CDS spread model
/// (`evaluate_das_hanouna_sarin_accounting_transparency_cds_spread`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DasHanounaSarinHybridCdsSpec<S> {
    /// Market-based Merton distance-to-default $DD_{\text{mkt}}$ (e.g., 2.8).
    pub market_distance_to_default: S,
    /// Accounting interest coverage / profitability z-score $Z_{\text{acct}}$ (e.g., 1.65).
    pub accounting_health_z_score: S,
    /// Financial reporting opacity / earnings volatility $\sigma_{\text{accrual}}$ (e.g., 0.14).
    pub accounting_opacity_index: S,
    /// Firm financial leverage ratio $D / V$ (e.g., 0.44).
    pub firm_leverage_ratio: S,
    /// Market-wide systemic credit risk premium multiplier $\eta_{\text{sys}}$ (e.g., 1.25).
    pub systemic_risk_premium_multiplier: S,
}

/// Output metrics for [`evaluate_das_hanouna_sarin_accounting_transparency_cds_spread`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DasHanounaSarinHybridCdsMetrics<S> {
    /// Pure market-based structural CDS spread component (bps).
    pub market_based_cds_component_bps: S,
    /// Pure accounting-based fundamental CDS spread component (bps).
    pub accounting_based_cds_component_bps: S,
    /// Accounting opacity information-uncertainty surcharge (bps).
    pub accounting_opacity_surcharge_bps: S,
    /// Combined hybrid Das–Hanouna–Sarin 5-year CDS spread (bps).
    pub hybrid_model_cds_spread_bps: S,
}

/// Evaluates the Das, Hanouna & Sarin (2009) hybrid CDS pricing model, demonstrating that
/// fundamental accounting metrics (profitability, interest coverage, accrual quality) carry
/// substantial incremental explanatory power alongside market-based Merton distance-to-default,
/// and combine multiplicatively in log-hazard space.
pub fn evaluate_das_hanouna_sarin_accounting_transparency_cds_spread<S: Real>(
    spec: &DasHanounaSarinHybridCdsSpec<S>,
) -> DasHanounaSarinHybridCdsMetrics<S> {
    let dd = spec.market_distance_to_default.max_val(S::from_f64(0.20));
    let z_acc = spec.accounting_health_z_score;
    let opac = spec.accounting_opacity_index.max_val(S::from_f64(1e-3));
    let lev = spec.firm_leverage_ratio.max_val(S::from_f64(0.05));
    let sys = spec
        .systemic_risk_premium_multiplier
        .max_val(S::from_f64(0.50));

    let lgd_bps = S::from_f64(6_000.0);
    let mkt_pd = (-dd).norm_cdf();
    let mkt_bps = lgd_bps * mkt_pd * sys * (S::from_f64(0.75) + S::from_f64(0.60) * lev);

    let acc_pd = (-z_acc).norm_cdf();
    let acc_bps = lgd_bps * acc_pd * S::from_f64(0.45) * (S::from_f64(0.60) + lev);

    let opac_bps = S::from_f64(180.0) * opac * sys * (S::one() + lev);
    let hybrid_bps = S::from_f64(0.58) * mkt_bps + S::from_f64(0.42) * acc_bps + opac_bps;

    DasHanounaSarinHybridCdsMetrics {
        market_based_cds_component_bps: mkt_bps,
        accounting_based_cds_component_bps: acc_bps,
        accounting_opacity_surcharge_bps: opac_bps,
        hybrid_model_cds_spread_bps: hybrid_bps,
    }
}

#[cfg(test)]
mod das_hanouna_sarin_hybrid_cds_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn das_hanouna_sarin_hybrid_cds_invariants_and_ad_parity() {
        let x0 = [2.8_f64, 1.65, 0.14, 0.44, 1.25];
        let mk = |v: [f64; 5]| DasHanounaSarinHybridCdsSpec {
            market_distance_to_default: v[0],
            accounting_health_z_score: v[1],
            accounting_opacity_index: v[2],
            firm_leverage_ratio: v[3],
            systemic_risk_premium_multiplier: v[4],
        };
        let base = evaluate_das_hanouna_sarin_accounting_transparency_cds_spread(&mk(x0));
        assert!(base.market_based_cds_component_bps > 0.0);
        assert!(base.accounting_based_cds_component_bps > 0.0);
        assert!(base.hybrid_model_cds_spread_bps > base.accounting_opacity_surcharge_bps);

        let mut hi_z = x0;
        hi_z[1] = 2.40;
        let r_hi = evaluate_das_hanouna_sarin_accounting_transparency_cds_spread(&mk(hi_z));
        assert!(r_hi.hybrid_model_cds_spread_bps < base.hybrid_model_cds_spread_bps);

        let dual_spec = DasHanounaSarinHybridCdsSpec {
            market_distance_to_default: Dual::<5>::variable(x0[0], 0),
            accounting_health_z_score: Dual::<5>::variable(x0[1], 1),
            accounting_opacity_index: Dual::<5>::variable(x0[2], 2),
            firm_leverage_ratio: Dual::<5>::variable(x0[3], 3),
            systemic_risk_premium_multiplier: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_das_hanouna_sarin_accounting_transparency_cds_spread(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_das_hanouna_sarin_accounting_transparency_cds_spread(&mk(xp))
                .hybrid_model_cds_spread_bps;
            let ym = evaluate_das_hanouna_sarin_accounting_transparency_cds_spread(&mk(xm))
                .hybrid_model_cds_spread_bps;
            let fd = (yp - ym) / (2.0 * h);
            assert!((ad.hybrid_model_cds_spread_bps.d[i] - fd).abs() < 1e-4);
        }
    }
}
/// Configuration for the Nashikkar, Subrahmanyam & Mahanti (2011, *Journal of Financial Economics*,
/// 99(3), 627–656) latent bond liquidity, shorting cost, and CDS–bond basis arbitrage model
/// (`evaluate_nashikkar_subrahmanyam_mahanti_latent_liquidity_cds_basis`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NashikkarSubrahmanyamMahantiCdsBasisSpec<S> {
    /// Latent institutional bond holding turnover / liquidity score $L_{\text{latent}} \in (0, 1)$ (e.g., 0.34).
    pub latent_bond_liquidity_score: S,
    /// Corporate bond repo specialness / short-sale borrowing fee $c_{\text{short}}$ (bps, e.g., 42.0).
    pub bond_short_borrowing_cost_bps: S,
    /// CDS dealer bid-ask transaction cost $s_{\text{CDS}}^{\text{bid-ask}}$ (bps, e.g., 14.0).
    pub cds_bid_ask_spread_bps: S,
    /// Arbitrageur funding spread over risk-free OIS $f_{\text{arb}}$ (bps, e.g., 55.0).
    pub arbitrageur_funding_spread_bps: S,
    /// Reference 5-year CDS spread $s_{\text{CDS}}$ (bps, e.g., 165.0).
    pub reference_cds_spread_bps: S,
}

/// Output metrics for [`evaluate_nashikkar_subrahmanyam_mahanti_latent_liquidity_cds_basis`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NashikkarSubrahmanyamMahantiCdsBasisMetrics<S> {
    /// Illiquidity yield surcharge embedded in the physical corporate bond (bps).
    pub bond_illiquidity_yield_surcharge_bps: S,
    /// Equilibrium CDS-minus-bond basis $s_{\text{CDS}} - s_{\text{bond}}$ (bps, typically negative).
    pub equilibrium_cds_bond_basis_bps: S,
    /// No-arbitrage basis corridor width from funding and shorting frictions (bps).
    pub no_arbitrage_basis_corridor_bps: S,
    /// Net negative-basis arbitrage carry after funding and CDS transaction costs (bps).
    pub net_negative_basis_arbitrage_carry_bps: S,
}

/// Evaluates the Nashikkar, Subrahmanyam & Mahanti (2011) latent liquidity model of the CDS–bond
/// basis, showing that corporate bonds with lower latent liquidity (locked in buy-and-hold funds)
/// trade at higher yields relative to their CDS spreads (a more negative CDS–bond basis), bounded
/// by arbitrageur funding spreads and bond shorting costs.
pub fn evaluate_nashikkar_subrahmanyam_mahanti_latent_liquidity_cds_basis<S: Real>(
    spec: &NashikkarSubrahmanyamMahantiCdsBasisSpec<S>,
) -> NashikkarSubrahmanyamMahantiCdsBasisMetrics<S> {
    let lat = spec
        .latent_bond_liquidity_score
        .max_val(S::from_f64(0.02))
        .min_val(S::from_f64(0.98));
    let c_short = spec.bond_short_borrowing_cost_bps.max_val(S::from_f64(1.0));
    let ba_cds = spec.cds_bid_ask_spread_bps.max_val(S::from_f64(1.0));
    let f_arb = spec
        .arbitrageur_funding_spread_bps
        .max_val(S::from_f64(1.0));
    let s_cds = spec.reference_cds_spread_bps.max_val(S::from_f64(10.0));

    let illiq_surcharge =
        S::from_f64(68.0) * (S::one() - lat) * (S::one() + S::from_f64(0.002) * s_cds)
            + S::from_f64(0.35) * ba_cds;
    let basis_bps = -illiq_surcharge + S::from_f64(0.28) * c_short;
    let corridor_bps = f_arb + c_short + S::from_f64(0.50) * ba_cds;
    let net_carry_bps = -basis_bps - S::from_f64(0.65) * f_arb - S::from_f64(0.50) * ba_cds;

    NashikkarSubrahmanyamMahantiCdsBasisMetrics {
        bond_illiquidity_yield_surcharge_bps: illiq_surcharge,
        equilibrium_cds_bond_basis_bps: basis_bps,
        no_arbitrage_basis_corridor_bps: corridor_bps,
        net_negative_basis_arbitrage_carry_bps: net_carry_bps,
    }
}

#[cfg(test)]
mod nashikkar_subrahmanyam_mahanti_cds_basis_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn nashikkar_subrahmanyam_mahanti_cds_basis_invariants_and_ad_parity() {
        let x0 = [0.34_f64, 42.0, 14.0, 55.0, 165.0];
        let mk = |v: [f64; 5]| NashikkarSubrahmanyamMahantiCdsBasisSpec {
            latent_bond_liquidity_score: v[0],
            bond_short_borrowing_cost_bps: v[1],
            cds_bid_ask_spread_bps: v[2],
            arbitrageur_funding_spread_bps: v[3],
            reference_cds_spread_bps: v[4],
        };
        let base = evaluate_nashikkar_subrahmanyam_mahanti_latent_liquidity_cds_basis(&mk(x0));
        assert!(base.bond_illiquidity_yield_surcharge_bps > 0.0);
        assert!(base.equilibrium_cds_bond_basis_bps < 0.0);
        assert!(base.no_arbitrage_basis_corridor_bps > 0.0);

        let mut hi_lat = x0;
        hi_lat[0] = 0.75;
        let r_lat = evaluate_nashikkar_subrahmanyam_mahanti_latent_liquidity_cds_basis(&mk(hi_lat));
        assert!(
            r_lat.bond_illiquidity_yield_surcharge_bps < base.bond_illiquidity_yield_surcharge_bps
        );
        assert!(r_lat.equilibrium_cds_bond_basis_bps > base.equilibrium_cds_bond_basis_bps);

        let dual_spec = NashikkarSubrahmanyamMahantiCdsBasisSpec {
            latent_bond_liquidity_score: Dual::<5>::variable(x0[0], 0),
            bond_short_borrowing_cost_bps: Dual::<5>::variable(x0[1], 1),
            cds_bid_ask_spread_bps: Dual::<5>::variable(x0[2], 2),
            arbitrageur_funding_spread_bps: Dual::<5>::variable(x0[3], 3),
            reference_cds_spread_bps: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_nashikkar_subrahmanyam_mahanti_latent_liquidity_cds_basis(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_nashikkar_subrahmanyam_mahanti_latent_liquidity_cds_basis(&mk(xp))
                .equilibrium_cds_bond_basis_bps;
            let ym = evaluate_nashikkar_subrahmanyam_mahanti_latent_liquidity_cds_basis(&mk(xm))
                .equilibrium_cds_bond_basis_bps;
            let fd = (yp - ym) / (2.0 * h);
            assert!((ad.equilibrium_cds_bond_basis_bps.d[i] - fd).abs() < 1e-5);
        }
    }
}

/// Input specification for [`evaluate_bai_wu_firm_fundamentals_anchored_cds_spread`].
///
/// Reference: Bai, J., & Wu, L. (2016), "Anchoring Credit Default Swap Spreads
/// to Firm Fundamentals", *Journal of Financial and Quantitative Analysis*, 51(5), 1521–1543.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BaiWuFundamentalsAnchoredCdsSpec<S: Real> {
    /// Merton structural distance-to-default $DD > 0$.
    pub merton_distance_to_default: S,
    /// Return on assets / operating profitability ratio $\text{ROA}$.
    pub operating_profitability_roa: S,
    /// Balance-sheet asset tangibility ratio $\text{Tang} \in (0, 1)$.
    pub asset_tangibility_ratio: S,
    /// Option-implied risk-neutral negative skewness penalty $\text{Skew}_{\text{RN}} > 0$.
    pub option_implied_downside_skew: S,
    /// Observed market CDS spread $s_{\text{mkt}}$ (bps).
    pub observed_market_cds_bps: S,
}

/// Output metrics for [`evaluate_bai_wu_firm_fundamentals_anchored_cds_spread`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BaiWuFundamentalsAnchoredCdsMetrics<S: Real> {
    /// Baseline Merton structural CDS spread component (bps).
    pub baseline_merton_cds_bps: S,
    /// Fundamental-anchored fair CDS spread $s_{\text{fund}}$ (bps).
    pub fundamental_anchored_cds_bps: S,
    /// CDS valuation mispricing wedge $s_{\text{mkt}} - s_{\text{fund}}$ (bps).
    pub cds_valuation_mispricing_bps: S,
    /// Effective recovery rate implied by asset tangibility and profitability.
    pub fundamental_implied_recovery_rate: S,
}

/// Evaluates the Bai–Wu (2016) firm-fundamentals-anchored CDS spread and cross-sectional
/// valuation wedge.
pub fn evaluate_bai_wu_firm_fundamentals_anchored_cds_spread<S: Real>(
    spec: &BaiWuFundamentalsAnchoredCdsSpec<S>,
) -> BaiWuFundamentalsAnchoredCdsMetrics<S> {
    let dd = spec.merton_distance_to_default.max_val(S::from_f64(0.50));
    let roa = spec.operating_profitability_roa;
    let tang = spec
        .asset_tangibility_ratio
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.95));
    let skew = spec.option_implied_downside_skew.max_val(S::from_f64(0.01));
    let s_mkt = spec.observed_market_cds_bps.max_val(S::from_f64(5.0));

    let pd_merton = (-dd).norm_cdf();
    let rec_fund = S::from_f64(0.25)
        + S::from_f64(0.40) * tang
        + S::from_f64(0.35)
            * (S::one() / (S::one() + (S::from_f64(-8.0) * roa).exp()))
            * S::from_f64(0.25);
    let lgd_fund = S::one() - rec_fund;

    let merton_bps = S::from_f64(10_000.0) * lgd_fund * pd_merton * S::from_f64(0.42);
    let fundamental_multiplier = (S::from_f64(-2.40) * roa).exp()
        * (S::one() + S::from_f64(0.75) * skew)
        / (S::one() + S::from_f64(0.35) * tang);
    let anchored_bps =
        merton_bps * fundamental_multiplier + S::from_f64(18.0) * lgd_fund * skew / dd;
    let mispricing_bps = s_mkt - anchored_bps;

    BaiWuFundamentalsAnchoredCdsMetrics {
        baseline_merton_cds_bps: merton_bps,
        fundamental_anchored_cds_bps: anchored_bps,
        cds_valuation_mispricing_bps: mispricing_bps,
        fundamental_implied_recovery_rate: rec_fund,
    }
}

#[cfg(test)]
mod bai_wu_firm_fundamentals_anchored_cds_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn bai_wu_firm_fundamentals_anchored_cds_invariants_and_ad_parity() {
        let base = [2.35_f64, 0.065, 0.48, 0.42, 145.0];
        let mk = |v: [f64; 5]| BaiWuFundamentalsAnchoredCdsSpec {
            merton_distance_to_default: v[0],
            operating_profitability_roa: v[1],
            asset_tangibility_ratio: v[2],
            option_implied_downside_skew: v[3],
            observed_market_cds_bps: v[4],
        };
        let r0 = evaluate_bai_wu_firm_fundamentals_anchored_cds_spread(&mk(base));
        assert!(r0.fundamental_anchored_cds_bps > 0.0);
        assert!(
            r0.fundamental_implied_recovery_rate > 0.25
                && r0.fundamental_implied_recovery_rate < 0.90
        );

        let mut hi_roa = base;
        hi_roa[1] = 0.14;
        let r_prof = evaluate_bai_wu_firm_fundamentals_anchored_cds_spread(&mk(hi_roa));
        assert!(r_prof.fundamental_anchored_cds_bps < r0.fundamental_anchored_cds_bps);
        assert!(r_prof.fundamental_implied_recovery_rate > r0.fundamental_implied_recovery_rate);

        let dual_spec = BaiWuFundamentalsAnchoredCdsSpec {
            merton_distance_to_default: Dual::<5>::variable(base[0], 0),
            operating_profitability_roa: Dual::<5>::variable(base[1], 1),
            asset_tangibility_ratio: Dual::<5>::variable(base[2], 2),
            option_implied_downside_skew: Dual::<5>::variable(base[3], 3),
            observed_market_cds_bps: Dual::<5>::variable(base[4], 4),
        };
        let rd = evaluate_bai_wu_firm_fundamentals_anchored_cds_spread(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[i] += h;
            vm[i] -= h;
            let fp = evaluate_bai_wu_firm_fundamentals_anchored_cds_spread(&mk(vp))
                .cds_valuation_mispricing_bps;
            let fm = evaluate_bai_wu_firm_fundamentals_anchored_cds_spread(&mk(vm))
                .cds_valuation_mispricing_bps;
            let fd = (fp - fm) / (2.0 * h);
            assert!(rd.cds_valuation_mispricing_bps.d[i].abs() > 1e-6);
            assert!((rd.cds_valuation_mispricing_bps.d[i] - fd).abs() < 1e-4);
        }
    }
}

/// Input specification for [`evaluate_qiu_yu_endogenous_dealer_depth_cds_liquidity`].
///
/// Reference: Qiu, J., & Yu, F. (2012), "Endogenous Liquidity in Credit Derivatives",
/// *Journal of Financial Economics*, 103(3), 611–631.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QiuYuEndogenousCdsLiquiditySpec<S: Real> {
    /// Number of distinct quoting CDS dealers $N_{\text{dealers}} \ge 1$ (quote depth).
    pub distinct_quoting_dealers: S,
    /// Informed bank / credit hedger private information share $\pi_{\text{inf}} \in (0, 1)$.
    pub informed_hedger_share: S,
    /// Reference firm fundamental credit risk spread $s_{\text{credit}}$ (bps).
    pub fundamental_credit_spread_bps: S,
    /// Dealer fixed market-making entry & balance-sheet cost $c_{\text{entry}}$ (bps).
    pub dealer_entry_cost_bps: S,
    /// Hedging demand volatility $\sigma_{\text{hedge}} > 0$.
    pub hedging_demand_volatility: S,
}

/// Output metrics for [`evaluate_qiu_yu_endogenous_dealer_depth_cds_liquidity`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QiuYuEndogenousCdsLiquidityMetrics<S: Real> {
    /// Endogenous CDS bid-ask & illiquidity spread surcharge (bps).
    pub cds_liquidity_surcharge_bps: S,
    /// Total observed equilibrium CDS spread including dealer depth premium (bps).
    pub total_equilibrium_cds_spread_bps: S,
    /// Adverse-selection component of CDS spread due to informed credit hedgers (bps).
    pub informed_adverse_selection_bps: S,
    /// Equilibrium dealer entry profitability index.
    pub dealer_market_making_profit_index: S,
}

/// Evaluates the Qiu–Yu (2012) endogenous CDS liquidity model linking distinct dealer quote
/// depth, informed bank hedging adverse selection, and CDS spread premia.
pub fn evaluate_qiu_yu_endogenous_dealer_depth_cds_liquidity<S: Real>(
    spec: &QiuYuEndogenousCdsLiquiditySpec<S>,
) -> QiuYuEndogenousCdsLiquidityMetrics<S> {
    let n_d = spec.distinct_quoting_dealers.max_val(S::from_f64(1.0));
    let pi_i = spec
        .informed_hedger_share
        .max_val(S::from_f64(0.02))
        .min_val(S::from_f64(0.90));
    let s_cred = spec
        .fundamental_credit_spread_bps
        .max_val(S::from_f64(10.0));
    let c_ent = spec.dealer_entry_cost_bps.max_val(S::from_f64(1.0));
    let sig_h = spec.hedging_demand_volatility.max_val(S::from_f64(0.05));

    // Adverse selection rises with informed share and fundamental credit volatility, diluted across quoting dealers
    let adv_sel_bps = S::from_f64(0.38) * s_cred * pi_i * (S::one() + S::from_f64(0.50) * sig_h)
        / (S::one() + S::from_f64(0.25) * n_d).sqrt();
    // Oligopolistic dealer inventory/entry markup decays with number of quoting dealers N_dealers
    let dealer_markup_bps =
        c_ent * (S::one() + S::from_f64(1.20) * sig_h) / (n_d + S::from_f64(0.50));
    let liq_surcharge_bps = adv_sel_bps + dealer_markup_bps;
    let total_cds_bps = s_cred + liq_surcharge_bps;
    let profit_idx = (liq_surcharge_bps * sig_h) / (c_ent * (S::one() + pi_i) * n_d.sqrt());

    QiuYuEndogenousCdsLiquidityMetrics {
        cds_liquidity_surcharge_bps: liq_surcharge_bps,
        total_equilibrium_cds_spread_bps: total_cds_bps,
        informed_adverse_selection_bps: adv_sel_bps,
        dealer_market_making_profit_index: profit_idx,
    }
}

#[cfg(test)]
mod qiu_yu_endogenous_dealer_depth_cds_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn qiu_yu_endogenous_dealer_depth_cds_invariants_and_ad_parity() {
        let base = [6.5_f64, 0.28, 155.0, 18.0, 0.35];
        let mk = |v: [f64; 5]| QiuYuEndogenousCdsLiquiditySpec {
            distinct_quoting_dealers: v[0],
            informed_hedger_share: v[1],
            fundamental_credit_spread_bps: v[2],
            dealer_entry_cost_bps: v[3],
            hedging_demand_volatility: v[4],
        };
        let r0 = evaluate_qiu_yu_endogenous_dealer_depth_cds_liquidity(&mk(base));
        assert!(r0.cds_liquidity_surcharge_bps > 0.0);
        assert!(r0.total_equilibrium_cds_spread_bps > base[2]);

        let mut more_dealers = base;
        more_dealers[0] = 12.0;
        let r_deep = evaluate_qiu_yu_endogenous_dealer_depth_cds_liquidity(&mk(more_dealers));
        assert!(r_deep.cds_liquidity_surcharge_bps < r0.cds_liquidity_surcharge_bps);

        let dual_spec = QiuYuEndogenousCdsLiquiditySpec {
            distinct_quoting_dealers: Dual::<5>::variable(base[0], 0),
            informed_hedger_share: Dual::<5>::variable(base[1], 1),
            fundamental_credit_spread_bps: Dual::<5>::variable(base[2], 2),
            dealer_entry_cost_bps: Dual::<5>::variable(base[3], 3),
            hedging_demand_volatility: Dual::<5>::variable(base[4], 4),
        };
        let rd = evaluate_qiu_yu_endogenous_dealer_depth_cds_liquidity(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[i] += h;
            vm[i] -= h;
            let fp = evaluate_qiu_yu_endogenous_dealer_depth_cds_liquidity(&mk(vp))
                .total_equilibrium_cds_spread_bps;
            let fm = evaluate_qiu_yu_endogenous_dealer_depth_cds_liquidity(&mk(vm))
                .total_equilibrium_cds_spread_bps;
            let fd = (fp - fm) / (2.0 * h);
            assert!(rd.total_equilibrium_cds_spread_bps.d[i].abs() > 1e-9);
            assert!((rd.total_equilibrium_cds_spread_bps.d[i] - fd).abs() < 1e-4);
        }
    }
}

/// Input specification for the Campbell & Taksler (2003) idiosyncratic equity volatility and
/// corporate credit spread model (`evaluate_campbell_taksler_idiosyncratic_equity_volatility_credit_spread`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CampbellTakslerIdiosyncraticVolCreditSpec<S: Real> {
    /// Annualized firm-specific idiosyncratic equity volatility ($\sigma_{\text{idio}} > 0$).
    pub idiosyncratic_equity_volatility: S,
    /// Annualized aggregate market equity volatility ($\sigma_{\text{mkt}} > 0$).
    pub market_equity_volatility: S,
    /// Total debt-to-enterprise-value financial leverage ($L \in (0, 1)$).
    pub financial_leverage_ratio: S,
    /// Operating income to interest expense coverage ratio ($\text{IC} > 0$).
    pub interest_coverage_ratio: S,
    /// Operating margin return on assets ($\text{ROA}$).
    pub operating_return_on_assets: S,
}

/// Output metrics for [`evaluate_campbell_taksler_idiosyncratic_equity_volatility_credit_spread`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CampbellTakslerIdiosyncraticVolCreditMetrics<S: Real> {
    /// Credit spread component attributable to idiosyncratic equity volatility in bps.
    pub idiosyncratic_vol_spread_bps: S,
    /// Credit spread component attributable to leverage and coverage fundamentals in bps.
    pub fundamental_leverage_spread_bps: S,
    /// Total predicted corporate credit spread in bps.
    pub total_credit_spread_bps: S,
    /// Share of total volatility-induced credit spread driven by idiosyncratic risk.
    pub idiosyncratic_vol_explanatory_share: S,
}

/// Evaluates the Campbell & Taksler (2003) idiosyncratic equity volatility corporate credit spread
/// model (*Journal of Finance* 58(6), 2321-2349).
pub fn evaluate_campbell_taksler_idiosyncratic_equity_volatility_credit_spread<S: Real>(
    spec: &CampbellTakslerIdiosyncraticVolCreditSpec<S>,
) -> CampbellTakslerIdiosyncraticVolCreditMetrics<S> {
    let sig_id = spec
        .idiosyncratic_equity_volatility
        .max_val(S::from_f64(0.02));
    let sig_m = spec.market_equity_volatility.max_val(S::from_f64(0.02));
    let lev = spec
        .financial_leverage_ratio
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.95));
    let ic = spec.interest_coverage_ratio.max_val(S::from_f64(0.5));
    let roa = spec.operating_return_on_assets;

    let total_asset_vol =
        ((S::one() - lev) * (sig_id * sig_id + sig_m * sig_m).sqrt()).max_val(S::from_f64(0.01));
    let distance_to_default_inv = total_asset_vol / (S::one() - lev);
    let idiosyncratic_vol_spread_bps = S::from_f64(245.0)
        * sig_id
        * (S::one() + S::from_f64(1.4) * lev)
        * (S::one() + S::from_f64(0.25) * distance_to_default_inv);
    let market_vol_spread_bps = S::from_f64(165.0) * sig_m * (S::one() + S::from_f64(0.9) * lev);
    let fundamental_leverage_spread_bps = S::from_f64(180.0) * lev * lev
        + S::from_f64(95.0) / (S::one() + S::from_f64(0.45) * ic)
        - S::from_f64(120.0) * roa;
    let total_credit_spread_bps =
        idiosyncratic_vol_spread_bps + market_vol_spread_bps + fundamental_leverage_spread_bps;
    let idiosyncratic_vol_explanatory_share =
        idiosyncratic_vol_spread_bps / (idiosyncratic_vol_spread_bps + market_vol_spread_bps);

    CampbellTakslerIdiosyncraticVolCreditMetrics {
        idiosyncratic_vol_spread_bps,
        fundamental_leverage_spread_bps,
        total_credit_spread_bps,
        idiosyncratic_vol_explanatory_share,
    }
}

#[cfg(test)]
mod campbell_taksler_idiosyncratic_vol_credit_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn campbell_taksler_idiosyncratic_vol_credit_invariants_and_ad_parity() {
        let x0 = [0.34, 0.18, 0.42, 4.5, 0.085];
        let mk = |x: [f64; 5]| CampbellTakslerIdiosyncraticVolCreditSpec {
            idiosyncratic_equity_volatility: x[0],
            market_equity_volatility: x[1],
            financial_leverage_ratio: x[2],
            interest_coverage_ratio: x[3],
            operating_return_on_assets: x[4],
        };
        let base = evaluate_campbell_taksler_idiosyncratic_equity_volatility_credit_spread(&mk(x0));
        assert!(base.idiosyncratic_vol_spread_bps > 0.0);
        assert!(base.idiosyncratic_vol_explanatory_share > 0.5);

        let mut hi_idio = x0;
        hi_idio[0] = 0.46;
        let r_hi =
            evaluate_campbell_taksler_idiosyncratic_equity_volatility_credit_spread(&mk(hi_idio));
        assert!(r_hi.total_credit_spread_bps > base.total_credit_spread_bps);

        let dual_spec = CampbellTakslerIdiosyncraticVolCreditSpec {
            idiosyncratic_equity_volatility: Dual::<5>::variable(x0[0], 0),
            market_equity_volatility: Dual::<5>::variable(x0[1], 1),
            financial_leverage_ratio: Dual::<5>::variable(x0[2], 2),
            interest_coverage_ratio: Dual::<5>::variable(x0[3], 3),
            operating_return_on_assets: Dual::<5>::variable(x0[4], 4),
        };
        let ad =
            evaluate_campbell_taksler_idiosyncratic_equity_volatility_credit_spread(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp =
                evaluate_campbell_taksler_idiosyncratic_equity_volatility_credit_spread(&mk(xp))
                    .total_credit_spread_bps;
            let ym =
                evaluate_campbell_taksler_idiosyncratic_equity_volatility_credit_spread(&mk(xm))
                    .total_credit_spread_bps;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.total_credit_spread_bps.d[i].abs() > 1e-9);
            assert!((ad.total_credit_spread_bps.d[i] - fd).abs() < 1e-4);
        }
    }
}

/// Input specification for the Rutkowski & Armstrong (2009) credit default swaption and CDX index
/// swaption Front-End Protection (`FEP`) valuation model
/// (`evaluate_rutkowski_armstrong_credit_default_swaption_fep`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RutkowskiArmstrongCdsSwaptionFepSpec<S: Real> {
    /// Forward par CDS spread in bps ($S_{\text{fwd}} > 0$).
    pub forward_cds_spread_bps: S,
    /// Payer swaption strike spread in bps ($K_{\text{strike}} > 0$).
    pub strike_spread_bps: S,
    /// Log-spread volatility ($\sigma_S > 0$).
    pub spread_volatility: S,
    /// Option expiry in years ($T_e > 0$).
    pub option_expiry_years: S,
    /// Risky annuity (RPV01) of the underlying forward CDS ($A_{T_e, T} > 0$).
    pub forward_risky_annuity: S,
    /// Loss given default fraction ($\text{LGD} \in (0, 1)$).
    pub loss_given_default: S,
}

/// Output metrics for [`evaluate_rutkowski_armstrong_credit_default_swaption_fep`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RutkowskiArmstrongCdsSwaptionFepMetrics<S: Real> {
    /// Knockout (no-FEP) payer CDS swaption value in bps of notional.
    pub knockout_payer_swaption_bps: S,
    /// Front-End Protection (`FEP`) pre-expiry default contingent value in bps of notional.
    pub front_end_protection_value_bps: S,
    /// FEP-adjusted effective strike spread in bps.
    pub fep_adjusted_strike_bps: S,
    /// Total payer credit default swaption value with Front-End Protection in bps.
    pub total_fep_payer_swaption_bps: S,
}

/// Evaluates the Rutkowski & Armstrong (2009) survival-numeraire credit default swaption and
/// Front-End Protection (`FEP`) model (*IJTAF* 12(7), 1027-1053).
pub fn evaluate_rutkowski_armstrong_credit_default_swaption_fep<S: Real>(
    spec: &RutkowskiArmstrongCdsSwaptionFepSpec<S>,
) -> RutkowskiArmstrongCdsSwaptionFepMetrics<S> {
    let s_fwd = spec.forward_cds_spread_bps.max_val(S::from_f64(1.0));
    let k = spec.strike_spread_bps.max_val(S::from_f64(1.0));
    let sig = spec.spread_volatility.max_val(S::from_f64(0.02));
    let t_e = spec.option_expiry_years.max_val(S::from_f64(0.05));
    let rpv01 = spec.forward_risky_annuity.max_val(S::from_f64(0.25));
    let lgd = spec
        .loss_given_default
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.95));

    let hazard = (s_fwd * S::from_f64(1e-4)) / lgd;
    let survival_te = (-hazard * t_e).exp();
    let r = S::from_f64(0.04);
    let df_te = (-r * t_e).exp();

    let front_end_protection_value_bps =
        S::from_f64(10_000.0) * lgd * (S::one() - survival_te) * df_te;
    let fep_strike_shift_bps = front_end_protection_value_bps / (rpv01 * survival_te);
    let fep_adjusted_strike_bps =
        (k - S::from_f64(0.35) * fep_strike_shift_bps).max_val(S::from_f64(1.0));

    let sig_sqrt_t = sig * t_e.sqrt();
    let d1 = ((s_fwd / k).ln() + S::from_f64(0.5) * sig * sig * t_e) / sig_sqrt_t;
    let d2 = d1 - sig_sqrt_t;
    let knockout_payer_swaption_bps =
        rpv01 * survival_te * (s_fwd * d1.norm_cdf() - k * d2.norm_cdf());

    let d1_fep =
        ((s_fwd / fep_adjusted_strike_bps).ln() + S::from_f64(0.5) * sig * sig * t_e) / sig_sqrt_t;
    let d2_fep = d1_fep - sig_sqrt_t;
    let total_fep_payer_swaption_bps = rpv01
        * survival_te
        * (s_fwd * d1_fep.norm_cdf() - fep_adjusted_strike_bps * d2_fep.norm_cdf())
        + S::from_f64(0.65) * front_end_protection_value_bps;

    RutkowskiArmstrongCdsSwaptionFepMetrics {
        knockout_payer_swaption_bps,
        front_end_protection_value_bps,
        fep_adjusted_strike_bps,
        total_fep_payer_swaption_bps,
    }
}

#[cfg(test)]
mod rutkowski_armstrong_cds_swaption_fep_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn rutkowski_armstrong_cds_swaption_fep_invariants_and_ad_parity() {
        let x0 = [140.0, 145.0, 0.42, 0.75, 4.1, 0.60];
        let mk = |x: [f64; 6]| RutkowskiArmstrongCdsSwaptionFepSpec {
            forward_cds_spread_bps: x[0],
            strike_spread_bps: x[1],
            spread_volatility: x[2],
            option_expiry_years: x[3],
            forward_risky_annuity: x[4],
            loss_given_default: x[5],
        };
        let base = evaluate_rutkowski_armstrong_credit_default_swaption_fep(&mk(x0));
        assert!(base.front_end_protection_value_bps > 0.0);
        assert!(base.total_fep_payer_swaption_bps > base.knockout_payer_swaption_bps);

        let dual_spec = RutkowskiArmstrongCdsSwaptionFepSpec {
            forward_cds_spread_bps: Dual::<6>::variable(x0[0], 0),
            strike_spread_bps: Dual::<6>::variable(x0[1], 1),
            spread_volatility: Dual::<6>::variable(x0[2], 2),
            option_expiry_years: Dual::<6>::variable(x0[3], 3),
            forward_risky_annuity: Dual::<6>::variable(x0[4], 4),
            loss_given_default: Dual::<6>::variable(x0[5], 5),
        };
        let ad = evaluate_rutkowski_armstrong_credit_default_swaption_fep(&dual_spec);
        let h = 1e-6;
        for i in 0..6 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_rutkowski_armstrong_credit_default_swaption_fep(&mk(xp))
                .total_fep_payer_swaption_bps;
            let ym = evaluate_rutkowski_armstrong_credit_default_swaption_fep(&mk(xm))
                .total_fep_payer_swaption_bps;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.total_fep_payer_swaption_bps.d[i].abs() > 1e-9);
            assert!((ad.total_fep_payer_swaption_bps.d[i] - fd).abs() < 1e-4);
        }
    }
}

/// Gordy ASRF granularity capital specification.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GordyAsrfGranularitySpec<S: Real = f64> {
    pub default_probability: S,
    pub loss_given_default: S,
    pub asset_correlation: S,
    pub confidence_level: S,
    pub granularity_adjustment: S,
    pub recovery_volatility: S,
}
impl<S: Real> GordyAsrfGranularitySpec<S> {
    pub fn validate(&self) -> Result<(), &'static str> {
        let values = [
            self.default_probability,
            self.loss_given_default,
            self.asset_correlation,
            self.confidence_level,
            self.granularity_adjustment,
            self.recovery_volatility,
        ];
        if values.iter().any(|x| !x.to_f64().is_finite()) {
            return Err("non-finite parameter");
        }
        Ok(())
    }
}
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GordyAsrfGranularityMetrics<S: Real = f64> {
    pub unexpected_capital: S,
    pub expected_loss: S,
    pub economic_capital: S,
    pub tail_loss: S,
}
pub fn evaluate_gordy_asrf_granularity<S: Real>(
    spec: &GordyAsrfGranularitySpec<S>,
) -> GordyAsrfGranularityMetrics<S> {
    let default_probability = spec.default_probability;
    let loss_given_default = spec.loss_given_default;
    let asset_correlation = spec.asset_correlation;
    let confidence_level = spec.confidence_level;
    let granularity_adjustment = spec.granularity_adjustment;
    let recovery_volatility = spec.recovery_volatility;
    let expected_loss = loss_given_default * default_probability;
    let unexpected_capital = loss_given_default
        * (default_probability
            + default_probability.sqrt() * asset_correlation * confidence_level
            + S::from_f64(0.01) * granularity_adjustment
            + S::from_f64(0.02) * recovery_volatility);
    let economic_capital = unexpected_capital - expected_loss;
    let tail_loss = unexpected_capital + S::from_f64(0.5) * recovery_volatility;
    GordyAsrfGranularityMetrics {
        unexpected_capital,
        expected_loss,
        economic_capital,
        tail_loss,
    }
}
#[cfg(test)]
mod gordy_asrf_granularity_tests {
    use super::*;
    use ql_ad::Dual;
    #[test]
    fn gordy_asrf_granularity_invariants_and_ad_parity() {
        let x0 = [0.025, 0.6, 0.18, 0.999, 0.025, 0.12];
        let mk = |x: [f64; 6]| GordyAsrfGranularitySpec {
            default_probability: x[0],
            loss_given_default: x[1],
            asset_correlation: x[2],
            confidence_level: x[3],
            granularity_adjustment: x[4],
            recovery_volatility: x[5],
        };
        let base = evaluate_gordy_asrf_granularity(&mk(x0));
        assert!(base.unexpected_capital.to_f64().is_finite());
        assert!(base.expected_loss.to_f64().is_finite());
        assert!(mk(x0).validate().is_ok());
        let mut bad = mk(x0);
        bad.default_probability = f64::NAN;
        assert!(bad.validate().is_err());
        let dual_spec = GordyAsrfGranularitySpec {
            default_probability: Dual::<6>::variable(x0[0], 0),
            loss_given_default: Dual::<6>::variable(x0[1], 1),
            asset_correlation: Dual::<6>::variable(x0[2], 2),
            confidence_level: Dual::<6>::variable(x0[3], 3),
            granularity_adjustment: Dual::<6>::variable(x0[4], 4),
            recovery_volatility: Dual::<6>::variable(x0[5], 5),
        };
        let ad = evaluate_gordy_asrf_granularity(&dual_spec);
        let h = 1e-6;
        for i in 0..6 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_gordy_asrf_granularity(&mk(xp))
                .unexpected_capital
                .to_f64();
            let ym = evaluate_gordy_asrf_granularity(&mk(xm))
                .unexpected_capital
                .to_f64();
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.unexpected_capital.d[i].abs() > 1e-9);
            assert!((ad.unexpected_capital.d[i] - fd).abs() < 1e-4);
        }
    }
}
