use ql_ad::Real;
use ql_vol::black_scholes_price;

#[derive(Clone, Debug, Copy, PartialEq)]
pub struct AcharyaFedsBankRunAndCocoSpec<T: Real = f64> {
    pub initial_securities_assets: T,
    pub asset_effective_duration: T,
    pub insured_deposits: T,
    pub uninsured_deposits: T,
    pub deposit_rate_beta: T,
    pub deposit_operating_cost_rate: T,
    pub at1_coco_principal: T,
    pub initial_short_rate: T,
    pub parallel_rate_shock: T,
    pub run_sensitivity_steepness: T,
    pub fire_sale_liquidation_haircut: T,
    pub coco_write_down_efficiency: T,
}
#[derive(Clone, Debug, Copy, PartialEq)]
pub struct AcharyaFedsBankRunAndCocoReport<T: Real = f64> {
    pub unrecognized_htm_duration_loss: T,
    pub deposit_franchise_value_no_run: T,
    pub deposit_franchise_value_with_run: T,
    pub endogenous_uninsured_run_fraction: T,
    pub fire_sale_liquidation_loss: T,
    pub economic_equity_no_run: T,
    pub economic_equity_with_run_pre_coco: T,
    pub economic_equity_post_coco_conversion: T,
    pub post_coco_stabilized_run_fraction: T,
    pub optimal_going_concern_cet1_trigger: T,
}

pub fn analyze_acharya_feds_bank_run_and_optimal_coco<T: Real>(
    s: &AcharyaFedsBankRunAndCocoSpec<T>,
) -> AcharyaFedsBankRunAndCocoReport<T> {
    let r1 = s.initial_short_rate + s.parallel_rate_shock;
    let a1 =
        s.initial_securities_assets * (-s.asset_effective_duration * s.parallel_rate_shock).exp();
    let loss = (s.initial_securities_assets - a1).max_val(T::zero());
    let margin = (T::one()
        - (s.deposit_rate_beta * r1 + s.deposit_operating_cost_rate)
            / r1.max_val(T::from_f64(1e-8)))
    .max_val(T::zero());
    let dfv = (s.insured_deposits + s.uninsured_deposits) * margin;
    let e0 = s.initial_securities_assets
        - s.insured_deposits
        - s.uninsured_deposits
        - s.at1_coco_principal;
    let assets_safe = s.initial_securities_assets.max_val(T::from_f64(1e-8));
    let kpre = (e0 - loss) / assets_safe;
    let run_pre =
        T::one() / (T::one() + (-s.run_sensitivity_steepness * (T::from_f64(0.06) - kpre)).exp());
    let dfv_run_pre = (s.insured_deposits + s.uninsured_deposits * (T::one() - run_pre)) * margin;
    let fire = s.uninsured_deposits * run_pre * s.fire_sale_liquidation_haircut;
    let eq_no_run = e0 - loss + dfv;
    let eq_pre = e0 - loss + dfv_run_pre - fire;
    let post_eq = eq_pre + s.coco_write_down_efficiency * s.at1_coco_principal;
    let kpost = post_eq / assets_safe;
    let run_post =
        T::one() / (T::one() + (-s.run_sensitivity_steepness * (T::from_f64(0.06) - kpost)).exp());
    let dfv_run_post = (s.insured_deposits + s.uninsured_deposits * (T::one() - run_post)) * margin;
    let fire_post = s.uninsured_deposits * run_post * s.fire_sale_liquidation_haircut;
    let eq_post = post_eq + dfv_run_post - fire_post;
    let opt_trig = T::from_f64(0.045)
        + (loss + s.uninsured_deposits * s.fire_sale_liquidation_haircut * T::from_f64(0.25))
            / assets_safe;
    AcharyaFedsBankRunAndCocoReport {
        unrecognized_htm_duration_loss: loss,
        deposit_franchise_value_no_run: dfv,
        deposit_franchise_value_with_run: dfv_run_pre,
        endogenous_uninsured_run_fraction: run_pre,
        fire_sale_liquidation_loss: fire,
        economic_equity_no_run: eq_no_run,
        economic_equity_with_run_pre_coco: eq_pre,
        economic_equity_post_coco_conversion: eq_post,
        post_coco_stabilized_run_fraction: run_post,
        optimal_going_concern_cet1_trigger: opt_trig,
    }
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub enum CocoTriggerPayoff<T: Real> {
    WriteDown { recovery_fraction: T },
    EquityConversion { conversion_price: T },
}
#[derive(Clone, Debug, PartialEq)]
pub struct CocoBondSpec<T: Real> {
    pub face_value: T,
    pub coupon_rate: T,
    pub coupon_times: Vec<f64>,
    pub maturity: f64,
    pub rate: T,
    pub credit_spread: T,
    pub spot: T,
    pub trigger_barrier: T,
    pub div_yield: T,
    pub eq_vol: T,
    pub trigger_payoff: CocoTriggerPayoff<T>,
}
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct CocoBondValuation<T: Real> {
    pub dirty_price: T,
    pub straight_bond_floor: T,
    pub coupon_loss_pv: T,
    pub principal_loss_pv: T,
    pub conversion_or_recovery_pv: T,
    pub trigger_probability: T,
}
fn hit_probability<T: Real>(
    s: &CocoBondSpec<T>,
    t: f64,
    stock_weight: bool,
    sig2: T,
    drift: T,
    ell: T,
    exp_factor: T,
) -> T {
    if s.trigger_barrier.val() <= 0.0 {
        return T::zero();
    }
    if s.spot.val() <= s.trigger_barrier.val() {
        return T::one();
    }
    if t <= 0.0 || s.eq_vol.val() <= 1e-14 {
        return T::zero();
    }
    let sig = s.eq_vol * T::from_f64(t.sqrt());
    let drift_t = if stock_weight { drift + sig2 } else { drift };
    let exp_factor_t = if stock_weight {
        (T::from_f64(2.0) * drift_t * ell / sig2)
            .max_val(T::from_f64(-80.0))
            .min_val(T::from_f64(80.0))
            .exp()
    } else {
        exp_factor
    };
    let a = ((ell - drift_t * t) / sig).norm_cdf();
    let b = exp_factor_t * ((ell + drift_t * t) / sig).norm_cdf();
    (a + b).max_val(T::zero()).min_val(T::one())
}
pub fn price_coco_bond_ds<T: Real>(s: &CocoBondSpec<T>) -> CocoBondValuation<T> {
    if s.maturity <= 0.0 || s.face_value.val() <= 0.0 {
        return CocoBondValuation {
            dirty_price: T::zero(),
            straight_bond_floor: T::zero(),
            coupon_loss_pv: T::zero(),
            principal_loss_pv: T::zero(),
            conversion_or_recovery_pv: T::zero(),
            trigger_probability: T::zero(),
        };
    }
    let lambda = s.credit_spread.max_val(T::zero());
    let sig2 = s.eq_vol * s.eq_vol;
    let drift = s.rate - s.div_yield - sig2 * T::from_f64(0.5);
    let hit_params_valid =
        s.trigger_barrier.val() > 0.0 && s.spot.val() > 0.0 && s.eq_vol.val() > 1e-14;
    let ell = if hit_params_valid {
        (s.trigger_barrier / s.spot).ln()
    } else {
        T::zero()
    };
    let exp_factor = if hit_params_valid {
        (T::from_f64(2.0) * drift * ell / sig2)
            .max_val(T::from_f64(-80.0))
            .min_val(T::from_f64(80.0))
            .exp()
    } else {
        T::one()
    };
    let df_m = (-(s.rate + lambda) * s.maturity).exp();
    let mut floor = s.face_value * df_m;
    let mut coupon_loss = T::zero();
    let mut dt_prev = 0.0;
    for &t in &s.coupon_times {
        let tau = (t - dt_prev).max(0.0);
        let c = s.face_value * s.coupon_rate * tau;
        let df = (-(s.rate + lambda) * t).exp();
        floor += c * df;
        coupon_loss += c * df * hit_probability(s, t, false, sig2, drift, ell, exp_factor);
        dt_prev = t;
    }
    let ph = hit_probability(s, s.maturity, false, sig2, drift, ell, exp_factor);
    let principal_loss = s.face_value * df_m * ph;
    let conversion = match s.trigger_payoff {
        CocoTriggerPayoff::WriteDown { recovery_fraction } => {
            s.face_value * recovery_fraction * df_m * ph
        }
        CocoTriggerPayoff::EquityConversion { conversion_price } => {
            s.face_value / conversion_price
                * s.spot
                * (-s.div_yield * s.maturity).exp()
                * hit_probability(s, s.maturity, true, sig2, drift, ell, exp_factor)
        }
    };
    CocoBondValuation {
        dirty_price: floor - coupon_loss - principal_loss + conversion,
        straight_bond_floor: floor,
        coupon_loss_pv: coupon_loss,
        principal_loss_pv: principal_loss,
        conversion_or_recovery_pv: conversion,
        trigger_probability: ph,
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DeSpiegeleerCoCoMandatoryConvSpec<T: Real = f64> {
    pub notional: T,
    pub spot: T,
    pub risk_free_rate: T,
    pub dividend_yield: T,
    pub credit_spread: T,
    pub maturity: T,
    pub coupon_rate: T,
    pub coupon_freq: usize,
    pub decs_lower_strike: T,
    pub decs_upper_strike: T,
    pub vol_lower_strike: T,
    pub vol_upper_strike: T,
    pub coco_cet1_trigger_spot: T,
    pub coco_ponv_trigger_spot: T,
    pub coco_conversion_floor_price: T,
    pub coco_equity_vol: T,
}
#[derive(Clone, Debug, Copy, PartialEq)]
pub struct DeSpiegeleerCoCoMandatoryConvReport<T: Real = f64> {
    pub decs_mandatory_convertible_value: T,
    pub percs_capped_convertible_value: T,
    pub decs_embedded_collar_value: T,
    pub decs_equity_delta: T,
    pub dual_trigger_coco_value: T,
    pub coco_cet1_trigger_probability: T,
    pub coco_ponv_writedown_probability: T,
    pub coco_implied_yield_spread_bps: T,
}
#[derive(Clone, Copy)]
struct HitPrecomputed<T: Real> {
    l: T,
    exp_factor: T,
}
fn hit<T: Real>(s: T, b: T, mu: T, sig: T, t: T) -> T {
    if b.val() >= s.val() {
        return T::one();
    }
    if b.val() <= 0. || sig.val() <= 1e-12 || t.val() <= 0. {
        return T::zero();
    }
    let l = (b / s).ln();
    let sig2 = sig * sig;
    let e_refl = (T::from_f64(2.0) * mu * l / sig2).exp();
    hit_with_precomputed(
        s,
        b,
        mu,
        sig,
        t,
        HitPrecomputed {
            l,
            exp_factor: e_refl,
        },
    )
}
fn hit_with_precomputed<T: Real>(s: T, b: T, mu: T, sig: T, t: T, params: HitPrecomputed<T>) -> T {
    if b.val() >= s.val() {
        return T::one();
    }
    if b.val() <= 0. || sig.val() <= 1e-12 || t.val() <= 0. {
        return T::zero();
    }
    let st = sig * t.sqrt();
    let a = ((params.l - mu * t) / st).norm_cdf();
    (a + params.exp_factor * ((params.l + mu * t) / st).norm_cdf())
        .max_val(T::zero())
        .min_val(T::one())
}
pub fn price_despiegeleer_coco_and_mandatory_convertible<T: Real>(
    s: &DeSpiegeleerCoCoMandatoryConvSpec<T>,
) -> DeSpiegeleerCoCoMandatoryConvReport<T> {
    let n = (s.coupon_freq.max(1) as f64 * s.maturity.val().round().max(1.0)) as usize;
    let dt = s.maturity / T::from_f64(n as f64);
    let rr = s.risk_free_rate + s.credit_spread;
    let div_df = (-s.dividend_yield * s.maturity).exp();
    let rr_df = (-rr * s.maturity).exp();
    let sig2 = s.coco_equity_vol * s.coco_equity_vol;
    let mu = s.risk_free_rate - s.dividend_yield - sig2 * 0.5;
    let mus = mu + sig2;
    let hit_params_valid = s.spot.val() > 0.0
        && s.coco_cet1_trigger_spot.val() > 0.0
        && s.coco_equity_vol.val() > 1e-12;
    let l = if hit_params_valid {
        (s.coco_cet1_trigger_spot / s.spot).ln()
    } else {
        T::zero()
    };
    let e_refl = if hit_params_valid {
        (T::from_f64(2.0) * mu * l / sig2).exp()
    } else {
        T::one()
    };
    let cpn_dt = s.notional * s.coupon_rate * dt;
    let mut coupons = T::zero();
    let mut loss = T::zero();
    for j in 1..=n {
        let t = dt * j as f64;
        let rr_df_t = (-rr * t).exp();
        let c_pv = cpn_dt * rr_df_t;
        coupons += c_pv;
        loss += c_pv
            * hit_with_precomputed(
                s.spot,
                s.coco_cet1_trigger_spot,
                mu,
                s.coco_equity_vol,
                t,
                HitPrecomputed {
                    l,
                    exp_factor: e_refl,
                },
            );
    }
    let cl = black_scholes_price(
        s.spot,
        s.decs_lower_strike,
        s.vol_lower_strike,
        s.maturity,
        s.risk_free_rate,
        s.dividend_yield,
        true,
    );
    let cu = black_scholes_price(
        s.spot,
        s.decs_upper_strike,
        s.vol_upper_strike,
        s.maturity,
        s.risk_free_rate,
        s.dividend_yield,
        true,
    );
    let ru = s.notional / s.decs_lower_strike;
    let rl = s.notional / s.decs_upper_strike;
    let fwd_ru = ru * s.spot * div_df;
    let collar = -ru * cl + rl * cu;
    let decs = coupons + fwd_ru + collar;
    let percs = coupons + fwd_ru - ru * cu;
    let d1 = |k: T, vol: T| {
        if vol.val() <= 1e-12 || s.maturity.val() <= 1e-12 {
            if s.spot.val() > k.val() {
                T::from_f64(1e6)
            } else {
                T::from_f64(-1e6)
            }
        } else {
            ((s.spot / k).ln()
                + (s.risk_free_rate - s.dividend_yield + vol * vol * 0.5) * s.maturity)
                / (vol * s.maturity.sqrt())
        }
    };
    let d1l = d1(s.decs_lower_strike, s.vol_lower_strike);
    let d1u = d1(s.decs_upper_strike, s.vol_upper_strike);
    let delta = div_df * (ru * (T::one() - d1l.norm_cdf()) + rl * d1u.norm_cdf());
    let straight = coupons + s.notional * rr_df;
    let pc = hit(
        s.spot,
        s.coco_cet1_trigger_spot,
        mu,
        s.coco_equity_vol,
        s.maturity,
    );
    let pp = hit(
        s.spot,
        s.coco_ponv_trigger_spot,
        mu,
        s.coco_equity_vol,
        s.maturity,
    );
    let pcs = hit(
        s.spot,
        s.coco_cet1_trigger_spot,
        mus,
        s.coco_equity_vol,
        s.maturity,
    );
    let pps = hit(
        s.spot,
        s.coco_ponv_trigger_spot,
        mus,
        s.coco_equity_vol,
        s.maturity,
    );
    let cp = s
        .coco_cet1_trigger_spot
        .max_val(s.coco_conversion_floor_price);
    let principal = s.notional * rr_df * pc - s.notional / cp * s.spot * div_df * (pcs - pps);
    let coco = straight - loss - principal;
    let spread = if coco.val() > 0. && straight.val() > 0. {
        T::from_f64(10000.0) * (s.credit_spread - (coco / straight).ln() / s.maturity)
    } else {
        T::zero()
    };
    DeSpiegeleerCoCoMandatoryConvReport {
        decs_mandatory_convertible_value: decs,
        percs_capped_convertible_value: percs,
        decs_embedded_collar_value: collar,
        decs_equity_delta: delta,
        dual_trigger_coco_value: coco,
        coco_cet1_trigger_probability: pc,
        coco_ponv_writedown_probability: pp,
        coco_implied_yield_spread_bps: spread,
    }
}
