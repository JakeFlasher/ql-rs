use crate::convertible_bond::{
    ConvertibleBondError, TridiagonalFactors, check_coupon_times, coupon_step_table,
    diffusion_stencil, tf_step_discounts, try_crr_step,
};
use ql_ad::Real;
use ql_vol::black_scholes_price;

/// Typed errors returned by checked CoCo bond and bail-in capital waterfall pricers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum CocoBondError {
    #[error("invalid CoCo bond input: {0}")]
    InvalidInput(&'static str),
    #[error("invalid CoCo numerical grid: {0}")]
    InvalidGrid(&'static str),
    #[error("non-finite CoCo bond value or AD derivative lane")]
    NonFinite,
}

fn require_positive_coco<T: Real>(
    values: impl IntoIterator<Item = T>,
    message: &'static str,
) -> Result<(), CocoBondError> {
    for v in values {
        if !v.all_lanes_finite() {
            return Err(CocoBondError::NonFinite);
        }
        if v.val() <= 0.0 {
            return Err(CocoBondError::InvalidInput(message));
        }
    }
    Ok(())
}

fn require_nonnegative_coco<T: Real>(
    values: impl IntoIterator<Item = T>,
    message: &'static str,
) -> Result<(), CocoBondError> {
    for v in values {
        if !v.all_lanes_finite() {
            return Err(CocoBondError::NonFinite);
        }
        if v.val() < 0.0 {
            return Err(CocoBondError::InvalidInput(message));
        }
    }
    Ok(())
}

fn require_finite_coco<T: Real>(values: impl IntoIterator<Item = T>) -> Result<(), CocoBondError> {
    for v in values {
        if !v.all_lanes_finite() {
            return Err(CocoBondError::NonFinite);
        }
    }
    Ok(())
}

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
    let run_state = |capital_ratio: T| {
        let run = T::one()
            / (T::one()
                + (-s.run_sensitivity_steepness * (T::from_f64(0.06) - capital_ratio)).exp());
        let dfv_run = (s.insured_deposits + s.uninsured_deposits * (T::one() - run)) * margin;
        let fire_loss = s.uninsured_deposits * run * s.fire_sale_liquidation_haircut;
        (run, dfv_run, fire_loss)
    };
    let kpre = (e0 - loss) / assets_safe;
    let (run_pre, dfv_run_pre, fire) = run_state(kpre);
    let eq_no_run = e0 - loss + dfv;
    let eq_pre = e0 - loss + dfv_run_pre - fire;
    let post_eq = e0 - loss + s.coco_write_down_efficiency * s.at1_coco_principal;
    let (run_post, dfv_run_post, fire_post) = run_state(post_eq / assets_safe);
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
    let drift_t = if stock_weight { drift + sig2 } else { drift };
    let exp_factor_t = if stock_weight && s.eq_vol.val() > 1e-12 {
        (T::from_f64(2.0) * drift_t * ell / sig2).exp()
    } else {
        exp_factor
    };
    hit_with_precomputed(
        s.spot,
        s.trigger_barrier,
        drift_t,
        s.eq_vol,
        T::from_f64(t),
        HitPrecomputed {
            l: ell,
            exp_factor: exp_factor_t,
        },
    )
}
pub fn price_coco_bond_ds<T: Real>(s: &CocoBondSpec<T>) -> CocoBondValuation<T> {
    try_price_coco_bond_ds(s).expect("invalid CoCo bond")
}

pub fn try_price_coco_bond_ds<T: Real>(
    s: &CocoBondSpec<T>,
) -> Result<CocoBondValuation<T>, ConvertibleBondError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        check_coupon_times(s.coupon_times.iter().copied(), s.maturity)?;
        if [s.spot, s.trigger_barrier]
            .iter()
            .any(|x| !x.all_lanes_finite() || x.val() <= 0.0)
            || [s.face_value, s.coupon_rate, s.credit_spread, s.eq_vol]
                .iter()
                .any(|x| !x.all_lanes_finite() || x.val() < 0.0)
            || [s.rate, s.div_yield].iter().any(|x| !x.all_lanes_finite())
        {
            return Err(ConvertibleBondError::InvalidInput("CoCo financial inputs"));
        }
        match s.trigger_payoff {
            CocoTriggerPayoff::WriteDown { recovery_fraction }
                if !recovery_fraction.all_lanes_finite()
                    || !(0.0..=1.0).contains(&recovery_fraction.val()) =>
            {
                return Err(ConvertibleBondError::InvalidInput(
                    "CoCo recovery must lie in [0, 1]",
                ));
            }
            CocoTriggerPayoff::EquityConversion { conversion_price }
                if !conversion_price.all_lanes_finite() || conversion_price.val() <= 0.0 =>
            {
                return Err(ConvertibleBondError::InvalidInput(
                    "positive CoCo conversion price required",
                ));
            }
            _ => (),
        }
        let lambda = s.credit_spread;
        let sig2 = s.eq_vol * s.eq_vol;
        let drift = s.rate - s.div_yield - sig2 * T::from_f64(0.5);
        let hit_params_valid =
            s.trigger_barrier.val() > 0.0 && s.spot.val() > 0.0 && s.eq_vol.val() > 1e-12;
        let ell = if hit_params_valid {
            (s.trigger_barrier / s.spot).ln()
        } else {
            T::zero()
        };
        let exp_factor = if hit_params_valid {
            (T::from_f64(2.0) * drift * ell / sig2).exp()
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
        let result = CocoBondValuation {
            dirty_price: floor - coupon_loss - principal_loss + conversion,
            straight_bond_floor: floor,
            coupon_loss_pv: coupon_loss,
            principal_loss_pv: principal_loss,
            conversion_or_recovery_pv: conversion,
            trigger_probability: ph,
        };
        if [
            result.dirty_price,
            floor,
            coupon_loss,
            principal_loss,
            conversion,
            ph,
        ]
        .iter()
        .any(|v| !v.all_lanes_finite())
        {
            return Err(ConvertibleBondError::NonFiniteValue);
        }
        Ok(result)
    })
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
    if b.val() <= 0. || t.val() <= 0. {
        return T::zero();
    }
    if sig.val() <= 1e-12 {
        return if (s * (mu * t).exp()).val() <= b.val() {
            T::one()
        } else {
            T::zero()
        };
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
    if b.val() <= 0. || t.val() <= 0. {
        return T::zero();
    }
    if sig.val() <= 1e-12 {
        return if (s * (mu * t).exp()).val() <= b.val() {
            T::one()
        } else {
            T::zero()
        };
    }
    let st = sig * t.sqrt();
    let a = (params.l - mu * t) / st;
    let z = (params.l + mu * t) / st;
    let reflected = if z.val() > -32.0 && params.exp_factor.all_lanes_finite() {
        params.exp_factor * z.norm_cdf()
    } else {
        // Combine before either the exponential or its tail derivatives lose
        // range: exp(c) * phi(z) = phi(a).
        let inv = -T::one() / z;
        let inv2 = inv * inv;
        let inv2_2 = inv2 * inv2;
        let inv2_3 = inv2_2 * inv2;
        let inv2_4 = inv2_3 * inv2;
        let inv2_5 = inv2_4 * inv2;
        a.norm_pdf()
            * inv
            * (T::one() - inv2 + inv2_2 * 3.0 - inv2_3 * 15.0 + inv2_4 * 105.0 - inv2_5 * 945.0)
    };
    (a.norm_cdf() + reflected)
        .max_val(T::zero())
        .min_val(T::one())
}
pub fn price_despiegeleer_coco_and_mandatory_convertible<T: Real>(
    s: &DeSpiegeleerCoCoMandatoryConvSpec<T>,
) -> DeSpiegeleerCoCoMandatoryConvReport<T> {
    // Regular coupon dates followed by a final short stub.
    let frequency = s.coupon_freq.max(1) as f64;
    let n = (frequency * s.maturity.val().max(0.0)).ceil() as usize;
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
    let mut coupons = T::zero();
    let mut loss = T::zero();
    let mut previous = T::zero();
    for j in 1..=n {
        let t = if j == n {
            s.maturity
        } else {
            T::from_f64(j as f64 / frequency)
        };
        let rr_df_t = (-rr * t).exp();
        let c_pv = s.notional * s.coupon_rate * (t - previous) * rr_df_t;
        previous = t;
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

/// Terminal mandatory conversion: DECS retains upside above the upper strike;
/// PERCS caps the value at par times upper/lower.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MandatoryLatticeCollar {
    Decs,
    Percs,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CoupledCoCoMandatoryLatticeSpec<T: Real = f64> {
    pub spot: T,
    pub face_value: T,
    pub maturity: T,
    pub rate: T,
    pub div_yield: T,
    pub credit_spread: T,
    pub vol: T,
    pub coupon_rate: T,
    pub coupon_times: Vec<T>,
    pub initial_cet1_ratio: T,
    pub cet1_equity_beta: T,
    pub cet1_drift: T,
    pub mda_threshold: T,
    pub cet1_trigger: T,
    /// An already declared point-of-non-viability event absorbs at time zero.
    pub ponv_declared: bool,
    /// EquityConversion.conversion_price is the minimum conversion price.
    pub trigger_payoff: CocoTriggerPayoff<T>,
    pub lower_strike: T,
    pub upper_strike: T,
    pub collar: MandatoryLatticeCollar,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CoupledCoCoMandatoryLatticeReport<T: Real = f64> {
    pub total_price: T,
    pub coupon_pv: T,
    pub cancelled_coupon_pv: T,
    pub trigger_settlement_pv: T,
    pub terminal_conversion_pv: T,
    pub trigger_probability: T,
}

/// Recombining equity/CET1 lattice. Trigger absorption precedes coupon payment;
/// cancelled coupons never accrue. Coupon dates are rounded to lattice dates.
/// Panics on invalid financial inputs or a CRR grid admitting arbitrage.
pub fn price_coupled_coco_mandatory_lattice<T: Real>(
    spec: &CoupledCoCoMandatoryLatticeSpec<T>,
    steps: usize,
) -> CoupledCoCoMandatoryLatticeReport<T> {
    try_price_coupled_coco_mandatory_lattice(spec, steps)
        .expect("invalid coupled CoCo mandatory lattice")
}

/// Checked recombining equity/CET1 lattice, rolling back any active AD tape on error.
pub fn try_price_coupled_coco_mandatory_lattice<T: Real>(
    spec: &CoupledCoCoMandatoryLatticeSpec<T>,
    steps: usize,
) -> Result<CoupledCoCoMandatoryLatticeReport<T>, CocoBondError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        if steps == 0 {
            return Err(CocoBondError::InvalidGrid("steps must be positive"));
        }
        try_validate_coupled_coco(spec)?;
        let n = steps;
        let dt = spec.maturity / n as f64;
        let (up, down, p) =
            try_crr_step(spec.rate - spec.div_yield, spec.vol, dt).map_err(|e| match e {
                ConvertibleBondError::InvalidInput(msg) => CocoBondError::InvalidGrid(msg),
                ConvertibleBondError::NonFiniteValue => CocoBondError::NonFinite,
            })?;
        let q = T::one() - p;
        let (_, discount) = tf_step_discounts(spec.rate, spec.credit_spread, dt);
        let coupons = try_coupled_coco_coupons(spec, n)?;
        let mut up_pows = vec![T::one(); n + 1];
        let mut down_pows = vec![T::one(); n + 1];
        for i in 1..=n {
            up_pows[i] = up_pows[i - 1] * up;
            down_pows[i] = down_pows[i - 1] * down;
        }
        // Columns: paid coupons, cancelled coupons, trigger payoff, terminal payoff,
        // undiscounted trigger probability.
        let mut values = vec![[T::zero(); 5]; n + 1];
        for k in (0..=n).rev() {
            let time = dt * k as f64;
            for j in 0..=k {
                let spot = spec.spot * up_pows[k - j] * down_pows[j];
                let capital = spec.initial_cet1_ratio
                    * (spec.cet1_equity_beta * (spot / spec.spot).ln() + spec.cet1_drift * time)
                        .exp();
                let triggered = spec.ponv_declared || capital.val() <= spec.cet1_trigger.val();
                let mut node = [T::zero(); 5];
                if triggered {
                    node[2] = coupled_coco_trigger_payoff(spec, spot);
                    node[4] = T::one();
                } else {
                    if k == n {
                        node[3] = coupled_coco_terminal_payoff(spec, spot);
                    } else {
                        for (column, value) in node.iter_mut().enumerate() {
                            *value = p * values[j][column] + q * values[j + 1][column];
                            if column != 4 {
                                *value *= discount;
                            }
                        }
                    }
                    if capital.val() < spec.mda_threshold.val() {
                        node[1] += coupons[k];
                    } else {
                        node[0] += coupons[k];
                    }
                }
                if !node.iter().all(Real::all_lanes_finite) {
                    return Err(CocoBondError::NonFinite);
                }
                values[j] = node;
            }
        }
        let [
            coupon_pv,
            cancelled_coupon_pv,
            trigger_settlement_pv,
            terminal_conversion_pv,
            trigger_probability,
        ] = values[0];
        let total_price = coupon_pv + trigger_settlement_pv + terminal_conversion_pv;
        if !total_price.all_lanes_finite() {
            return Err(CocoBondError::NonFinite);
        }
        Ok(CoupledCoCoMandatoryLatticeReport {
            total_price,
            coupon_pv,
            cancelled_coupon_pv,
            trigger_settlement_pv,
            terminal_conversion_pv,
            trigger_probability,
        })
    })
}

fn try_validate_coupled_coco<T: Real>(
    spec: &CoupledCoCoMandatoryLatticeSpec<T>,
) -> Result<(), CocoBondError> {
    require_positive_coco(
        [
            spec.spot,
            spec.face_value,
            spec.maturity,
            spec.lower_strike,
            spec.upper_strike,
            spec.initial_cet1_ratio,
        ],
        "spot, principal, maturity, strikes and initial CET1 must be positive",
    )?;
    require_finite_coco([spec.rate, spec.div_yield, spec.cet1_drift])?;
    require_nonnegative_coco(
        [
            spec.vol,
            spec.credit_spread,
            spec.coupon_rate,
            spec.cet1_equity_beta,
            spec.mda_threshold,
            spec.cet1_trigger,
        ],
        "volatility, spread, coupon and capital parameters must be non-negative",
    )?;
    if spec.lower_strike.val() > spec.upper_strike.val() {
        return Err(CocoBondError::InvalidInput(
            "mandatory strikes must be ordered",
        ));
    }
    if spec.cet1_trigger.val() > spec.mda_threshold.val() {
        return Err(CocoBondError::InvalidInput(
            "MDA threshold must not be below the absorption trigger",
        ));
    }
    match spec.trigger_payoff {
        CocoTriggerPayoff::WriteDown { recovery_fraction } => {
            if !recovery_fraction.all_lanes_finite() {
                return Err(CocoBondError::NonFinite);
            }
            if !(0.0..=1.0).contains(&recovery_fraction.val()) {
                return Err(CocoBondError::InvalidInput(
                    "write-down recovery must be in [0, 1]",
                ));
            }
        }
        CocoTriggerPayoff::EquityConversion { conversion_price } => {
            if !conversion_price.all_lanes_finite() {
                return Err(CocoBondError::NonFinite);
            }
            if conversion_price.val() <= 0.0 {
                return Err(CocoBondError::InvalidInput(
                    "conversion floor must be positive",
                ));
            }
        }
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CoupledCoCoMandatoryPdeConfig<T: Real = f64> {
    pub spot_nodes: usize,
    pub cet1_nodes: usize,
    pub time_steps: usize,
    pub cet1_idiosyncratic_vol: T,
    pub cet1_mean_reversion_speed: T,
    pub cet1_long_run_ratio: T,
    pub spot_std_devs: f64,
    pub cet1_upper_multiple: f64,
}

impl Default for CoupledCoCoMandatoryPdeConfig<f64> {
    fn default() -> Self {
        Self {
            spot_nodes: 61,
            cet1_nodes: 41,
            time_steps: 60,
            cet1_idiosyncratic_vol: 0.0,
            cet1_mean_reversion_speed: 0.0,
            cet1_long_run_ratio: 0.12,
            spot_std_devs: 4.0,
            cet1_upper_multiple: 2.5,
        }
    }
}

struct CocoAdi<T: Real> {
    nx: usize,
    ny: usize,
    x: Vec<[T; 3]>,
    y: Vec<[T; 3]>,
    x_disc: TridiagonalFactors<T>,
    x_prob: TridiagonalFactors<T>,
    y_disc: TridiagonalFactors<T>,
    y_prob: TridiagonalFactors<T>,
    cross: T,
    discount: T,
    boundary: Vec<[T; 5]>,
    absorbing: bool,
}
impl<T: Real> CocoAdi<T> {
    fn try_build_x_factors(
        x: &[[T; 3]],
        discount: T,
        h: T,
        discounted: bool,
    ) -> Result<TridiagonalFactors<T>, CocoBondError> {
        let len = x.len();
        let disc_term = if discounted {
            discount * 0.5
        } else {
            T::zero()
        };
        let mut lower = Vec::with_capacity(len);
        let mut diag = Vec::with_capacity(len);
        let mut upper = Vec::with_capacity(len);
        for a in x {
            lower.push(-h * a[0]);
            diag.push(T::one() - h * (a[1] - disc_term));
            upper.push(-h * a[2]);
        }
        TridiagonalFactors::try_new(lower, diag, upper).map_err(|e| match e {
            ConvertibleBondError::InvalidInput(msg) => CocoBondError::InvalidGrid(msg),
            ConvertibleBondError::NonFiniteValue => CocoBondError::NonFinite,
        })
    }

    fn try_build_y_factors(
        y: &[[T; 3]],
        discount: T,
        h: T,
        absorbing: bool,
        discounted: bool,
    ) -> Result<TridiagonalFactors<T>, CocoBondError> {
        let len = y.len();
        let disc_term = if discounted {
            discount * 0.5
        } else {
            T::zero()
        };
        let mut lower = Vec::with_capacity(len);
        let mut diag = Vec::with_capacity(len);
        let mut upper = Vec::with_capacity(len);
        for (j, a) in y.iter().enumerate() {
            if absorbing && j == 0 {
                lower.push(T::zero());
                diag.push(T::one());
                upper.push(T::zero());
            } else {
                lower.push(-h * a[0]);
                diag.push(T::one() - h * (a[1] - disc_term));
                upper.push(-h * a[2]);
            }
        }
        TridiagonalFactors::try_new(lower, diag, upper).map_err(|e| match e {
            ConvertibleBondError::InvalidInput(msg) => CocoBondError::InvalidGrid(msg),
            ConvertibleBondError::NonFiniteValue => CocoBondError::NonFinite,
        })
    }

    fn pin(&self, u: &mut [[T; 5]]) {
        if self.absorbing {
            for i in 0..self.nx {
                u[i * self.ny] = self.boundary[i];
            }
        }
    }
    fn apply_into(&self, u: &[[T; 5]], axis: usize, out: &mut [[T; 5]]) {
        out.fill([T::zero(); 5]);
        for i in 0..self.nx {
            for j in 0..self.ny {
                if self.absorbing && j == 0 {
                    continue;
                }
                let n = i * self.ny + j;
                if axis == 0 {
                    if i > 0 && i + 1 < self.nx && j > 0 && j + 1 < self.ny {
                        for m in 0..5 {
                            out[n][m] = self.cross
                                * (u[n + self.ny + 1][m]
                                    - u[n + self.ny - 1][m]
                                    - u[n - self.ny + 1][m]
                                    + u[n - self.ny - 1][m]);
                        }
                    }
                } else {
                    let (pos, len, stride, a) = if axis == 1 {
                        (i, self.nx, self.ny, self.x[i])
                    } else {
                        (j, self.ny, 1, self.y[j])
                    };
                    let half_disc = self.discount * 0.5;
                    for m in 0..5 {
                        let mut val = a[1] * u[n][m];
                        if pos > 0 {
                            val += a[0] * u[n - stride][m];
                        }
                        if pos + 1 < len {
                            val += a[2] * u[n + stride][m];
                        }
                        if m < 4 {
                            val -= half_disc * u[n][m];
                        }
                        out[n][m] = val;
                    }
                }
            }
        }
    }
    fn sweep_into(
        &self,
        rhs: &[[T; 5]],
        old: &[[T; 5]],
        h: T,
        axis: usize,
        solution: &mut [T],
        out: &mut [[T; 5]],
    ) {
        if axis == 1 {
            let line_sol = &mut solution[..self.nx];
            for j in 0..self.ny {
                if self.absorbing && j == 0 {
                    for i in 0..self.nx {
                        out[i * self.ny] = self.boundary[i];
                    }
                    continue;
                }
                for m in 0..5 {
                    for (i, slot) in line_sol.iter_mut().enumerate() {
                        let n = i * self.ny + j;
                        *slot = rhs[n][m] - h * old[n][m];
                    }
                    if m < 4 {
                        self.x_disc.solve(line_sol);
                    } else {
                        self.x_prob.solve(line_sol);
                    }
                    for (i, &val) in line_sol.iter().enumerate() {
                        out[i * self.ny + j][m] = val;
                    }
                }
            }
        } else {
            let line_sol = &mut solution[..self.ny];
            for i in 0..self.nx {
                let row_offset = i * self.ny;
                for m in 0..5 {
                    for (j, slot) in line_sol.iter_mut().enumerate() {
                        *slot = if self.absorbing && j == 0 {
                            self.boundary[i][m]
                        } else {
                            let n = row_offset + j;
                            rhs[n][m] - h * old[n][m]
                        };
                    }
                    if m < 4 {
                        self.y_disc.solve(line_sol);
                    } else {
                        self.y_prob.solve(line_sol);
                    }
                    for (j, &val) in line_sol.iter().enumerate() {
                        out[row_offset + j][m] = val;
                    }
                }
            }
        }
        self.pin(out);
    }
}

/// Continuously monitored log-spot/log-CET1 Craig–Sneyd solver (theta = 1/2).
/// Mesh selection and coupon/MDA classification are piecewise differentiable.
pub fn price_coupled_coco_mandatory_adi_pde<T: Real>(
    spec: &CoupledCoCoMandatoryLatticeSpec<T>,
    config: &CoupledCoCoMandatoryPdeConfig<T>,
) -> CoupledCoCoMandatoryLatticeReport<T> {
    try_price_coupled_coco_mandatory_adi_pde(spec, config)
        .expect("invalid coupled CoCo mandatory ADI PDE")
}

/// Checked continuously monitored log-spot/log-CET1 Craig–Sneyd solver (theta = 1/2),
/// rolling back any active AD tape on error.
pub fn try_price_coupled_coco_mandatory_adi_pde<T: Real>(
    spec: &CoupledCoCoMandatoryLatticeSpec<T>,
    config: &CoupledCoCoMandatoryPdeConfig<T>,
) -> Result<CoupledCoCoMandatoryLatticeReport<T>, CocoBondError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        try_validate_coupled_coco(spec)?;
        if config.spot_nodes < 7 || config.cet1_nodes < 5 || config.time_steps < 2 {
            return Err(CocoBondError::InvalidGrid(
                "spot_nodes >= 7, cet1_nodes >= 5 and time_steps >= 2 required",
            ));
        }
        require_nonnegative_coco(
            [
                config.cet1_idiosyncratic_vol,
                config.cet1_mean_reversion_speed,
            ],
            "CET1 idiosyncratic vol and mean-reversion speed must be non-negative",
        )?;
        require_positive_coco(
            [config.cet1_long_run_ratio],
            "CET1 long-run ratio must be positive",
        )?;
        if !config.spot_std_devs.is_finite() || !config.cet1_upper_multiple.is_finite() {
            return Err(CocoBondError::NonFinite);
        }
        if config.spot_std_devs < 2.0 {
            return Err(CocoBondError::InvalidGrid("spot_std_devs must be >= 2.0"));
        }
        if config.cet1_upper_multiple <= 1.05 {
            return Err(CocoBondError::InvalidGrid(
                "cet1_upper_multiple must be > 1.05",
            ));
        }
        let dt = spec.maturity / config.time_steps as f64;
        let coupons = try_coupled_coco_coupons(spec, config.time_steps)?;
        let payoff = |spot| coupled_coco_trigger_payoff(spec, spot);
        let build_report =
            |v: [T; 5]| -> Result<CoupledCoCoMandatoryLatticeReport<T>, CocoBondError> {
                let total_price = v[0] + v[2] + v[3];
                if !v.iter().all(Real::all_lanes_finite) || !total_price.all_lanes_finite() {
                    return Err(CocoBondError::NonFinite);
                }
                Ok(CoupledCoCoMandatoryLatticeReport {
                    total_price,
                    coupon_pv: v[0],
                    cancelled_coupon_pv: v[1],
                    trigger_settlement_pv: v[2],
                    terminal_conversion_pv: v[3],
                    trigger_probability: v[4],
                })
            };
        if spec.ponv_declared || spec.initial_cet1_ratio.val() <= spec.cet1_trigger.val() {
            return build_report([T::zero(), T::zero(), payoff(spec.spot), T::zero(), T::one()]);
        }
        let nx = config.spot_nodes;
        let ny = config.cet1_nodes;
        let variance = spec.vol * spec.vol;
        let drift = spec.rate - spec.div_yield - variance * 0.5;
        let abs_drift = if drift.val() < 0.0 { -drift } else { drift };
        let xmax = (spec.vol * spec.maturity.sqrt() * config.spot_std_devs
            + abs_drift * spec.maturity)
            .max_val(T::from_f64(0.5));
        let yvariance = spec.cet1_equity_beta * spec.cet1_equity_beta * variance
            + config.cet1_idiosyncratic_vol * config.cet1_idiosyncratic_vol;
        let absorbing = spec.cet1_trigger.val() > 0.0;
        // With no trigger, center a nonabsorbing log-capital mesh on current CET1.
        let y0 = if absorbing {
            (spec.initial_cet1_ratio / spec.cet1_trigger).ln()
        } else {
            let diffusion = if yvariance.val() > 0.0 {
                (yvariance * spec.maturity).sqrt() * config.spot_std_devs
            } else {
                T::zero()
            };
            let capital_drift = spec.cet1_equity_beta * drift + spec.cet1_drift;
            let absolute = if capital_drift.val() < 0.0 {
                -capital_drift
            } else {
                capital_drift
            };
            (diffusion + absolute * spec.maturity).max_val(T::from_f64(0.5))
        };
        let target = y0 + (config.cet1_long_run_ratio / spec.initial_cet1_ratio).ln();
        let ymax = if absorbing {
            (y0 + T::from_f64(0.5)).max_val(
                (spec.initial_cet1_ratio / spec.cet1_trigger * config.cet1_upper_multiple)
                    .max_val(T::from_f64(2.0))
                    .ln(),
            )
        } else {
            y0 * 2.0
        };
        let dx = xmax * 2.0 / (nx - 1) as f64;
        let dy = ymax / (ny - 1) as f64;
        let mut x = vec![diffusion_stencil(variance, drift, dx); nx];
        let lower_inward = drift.max_val(T::zero()) / dx;
        let upper_inward = (-drift).max_val(T::zero()) / dx;
        x[0] = [T::zero(), -lower_inward, lower_inward];
        x[nx - 1] = [upper_inward, -upper_inward, T::zero()];
        let mut y = Vec::with_capacity(ny);
        for j in 0..ny {
            let mu = spec.cet1_equity_beta * drift
                + spec.cet1_drift
                + config.cet1_mean_reversion_speed * (target - dy * j as f64);
            y.push(if j == ny - 1 {
                let inward = (-mu).max_val(T::zero()) / dy;
                [inward, -inward, T::zero()]
            } else if j == 0 {
                let inward = mu.max_val(T::zero()) / dy;
                [T::zero(), -inward, inward]
            } else {
                diffusion_stencil(yvariance, mu, dy)
            });
        }
        let spots: Vec<T> = (0..nx)
            .map(|i| spec.spot * (-xmax + dx * i as f64).exp())
            .collect();
        let discount = spec.rate + spec.credit_spread;
        let half_dt = dt * 0.5;
        let x_disc = CocoAdi::try_build_x_factors(&x, discount, half_dt, true)?;
        let x_prob = CocoAdi::try_build_x_factors(&x, discount, half_dt, false)?;
        let y_disc = CocoAdi::try_build_y_factors(&y, discount, half_dt, absorbing, true)?;
        let y_prob = CocoAdi::try_build_y_factors(&y, discount, half_dt, absorbing, false)?;
        let adi = CocoAdi {
            nx,
            ny,
            x,
            y,
            x_disc,
            x_prob,
            y_disc,
            y_prob,
            cross: spec.cet1_equity_beta * variance / (dx * dy) * 0.25,
            discount,
            boundary: spots
                .iter()
                .map(|&s| [T::zero(), T::zero(), payoff(s), T::zero(), T::one()])
                .collect(),
            absorbing,
        };
        let mut u = vec![[T::zero(); 5]; nx * ny];
        let mut a0 = vec![[T::zero(); 5]; nx * ny];
        let mut a1 = vec![[T::zero(); 5]; nx * ny];
        let mut a2 = vec![[T::zero(); 5]; nx * ny];
        let mut predictor = vec![[T::zero(); 5]; nx * ny];
        let mut first = vec![[T::zero(); 5]; nx * ny];
        let mut next = vec![[T::zero(); 5]; nx * ny];
        let mut corrected = vec![[T::zero(); 5]; nx * ny];
        let mut solution = vec![T::zero(); nx.max(ny)];
        let add_coupon = |u: &mut [[T; 5]], coupon: T| {
            for i in 0..nx {
                for j in 0..ny {
                    if absorbing && j == 0 {
                        continue;
                    }
                    let capital = spec.initial_cet1_ratio * (dy * j as f64 - y0).exp();
                    let m = if capital.val() < spec.mda_threshold.val() {
                        1
                    } else {
                        0
                    };
                    u[i * ny + j][m] += coupon;
                }
            }
        };
        for i in 0..nx {
            for j in 0..ny {
                u[i * ny + j][3] = coupled_coco_terminal_payoff(spec, spots[i]);
            }
        }
        adi.pin(&mut u);
        add_coupon(&mut u, coupons[config.time_steps]);
        for k in (0..config.time_steps).rev() {
            // Predictor followed by the two directional solves. Each solve subtracts
            // theta * dt * A_j(u), using the same old state in both CS passes.
            adi.apply_into(&u, 0, &mut a0);
            adi.apply_into(&u, 1, &mut a1);
            adi.apply_into(&u, 2, &mut a2);
            predictor.copy_from_slice(&u);
            for n in 0..u.len() {
                for m in 0..5 {
                    predictor[n][m] += dt * (a0[n][m] + a1[n][m] + a2[n][m]);
                }
            }
            adi.pin(&mut predictor);
            adi.sweep_into(&predictor, &a1, half_dt, 1, &mut solution, &mut first);
            adi.sweep_into(&first, &a2, half_dt, 2, &mut solution, &mut next);
            // A zero primal cross coefficient can still carry an AD derivative.
            adi.apply_into(&next, 0, &mut corrected);
            for n in 0..u.len() {
                for m in 0..5 {
                    predictor[n][m] += half_dt * (corrected[n][m] - a0[n][m]);
                }
            }
            adi.pin(&mut predictor);
            adi.sweep_into(&predictor, &a1, half_dt, 1, &mut solution, &mut first);
            adi.sweep_into(&first, &a2, half_dt, 2, &mut solution, &mut next);
            add_coupon(&mut next, coupons[k]);
            std::mem::swap(&mut u, &mut next);
        }
        let ix = (nx - 1) / 2;
        let wx = T::from_f64((nx - 1) as f64 * 0.5 - ix as f64);
        let jy = ((y0 / dy).val().floor() as usize).min(ny - 2);
        let wy = y0 / dy - T::from_f64(jy as f64);
        let v = std::array::from_fn(|m| {
            let at = |i: usize| u[i * ny + jy][m] * (T::one() - wy) + u[i * ny + jy + 1][m] * wy;
            at(ix) * (T::one() - wx) + at(ix + 1) * wx
        });
        build_report(v)
    })
}

fn try_coupled_coco_coupons<T: Real>(
    spec: &CoupledCoCoMandatoryLatticeSpec<T>,
    n: usize,
) -> Result<Vec<T>, CocoBondError> {
    if spec.coupon_times.iter().any(|t| !t.all_lanes_finite()) {
        return Err(CocoBondError::NonFinite);
    }
    check_coupon_times(
        spec.coupon_times.iter().map(|t| t.val()),
        spec.maturity.val(),
    )
    .map_err(|e| match e {
        ConvertibleBondError::InvalidInput(msg) => CocoBondError::InvalidInput(msg),
        ConvertibleBondError::NonFiniteValue => CocoBondError::NonFinite,
    })?;
    Ok(coupon_step_table(
        spec.coupon_times
            .iter()
            .map(|&time| (time, spec.coupon_rate)),
        spec.face_value,
        spec.maturity / n as f64,
        n,
    ))
}

fn coupled_coco_trigger_payoff<T: Real>(spec: &CoupledCoCoMandatoryLatticeSpec<T>, spot: T) -> T {
    match spec.trigger_payoff {
        CocoTriggerPayoff::WriteDown { recovery_fraction } => spec.face_value * recovery_fraction,
        CocoTriggerPayoff::EquityConversion { conversion_price } => {
            spec.face_value * (spot / conversion_price).min_val(T::one())
        }
    }
}

fn coupled_coco_terminal_payoff<T: Real>(spec: &CoupledCoCoMandatoryLatticeSpec<T>, spot: T) -> T {
    match spec.collar {
        MandatoryLatticeCollar::Decs => {
            if spot.val() < spec.lower_strike.val() {
                spec.face_value * spot / spec.lower_strike
            } else if spot.val() > spec.upper_strike.val() {
                spec.face_value * spot / spec.upper_strike
            } else {
                spec.face_value
            }
        }
        MandatoryLatticeCollar::Percs => {
            spec.face_value * spot.min_val(spec.upper_strike) / spec.lower_strike
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BailInAllocationRule {
    StatutoryAbsolutePriority,
    ProRataSubordinated,
}

#[derive(Clone, Debug, PartialEq)]
pub struct BailInCapitalWaterfallSpec<T: Real = f64> {
    pub initial_cet1_ratio: T,
    pub cet1_vol: T,
    pub cet1_drift: T,
    pub risk_weighted_assets: T,
    pub maturity: T,
    pub rate: T,
    pub credit_spread: T,
    pub mda_threshold: T,
    pub at1_trigger: T,
    pub ponv_trigger: T,
    pub at1_notional: T,
    pub at1_coupon_rate: T,
    pub at1_recapitalization_efficiency: T,
    pub at1_equity_dilution_share: T,
    pub tier2_notional: T,
    pub tier2_coupon_rate: T,
    pub senior_mrel_notional: T,
    pub senior_mrel_coupon_rate: T,
    pub resolution_deadweight_loss_fraction: T,
    pub allocation_rule: BailInAllocationRule,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BailInCapitalWaterfallReport<T: Real = f64> {
    pub at1_value: T,
    pub tier2_value: T,
    pub senior_mrel_value: T,
    pub common_equity_value: T,
    pub deadweight_loss_pv: T,
    pub total_capital_value: T,
    pub at1_trigger_probability: T,
    pub ponv_trigger_probability: T,
    pub tier2_shielding_uplift_from_at1: T,
}

/// Coupled pre-/post-AT1 induction on 81 uniform log-CET1 nodes. Interpolation
/// retains AD weights with a flat upper boundary. Recapitalization precedes
/// post-AT1 PONV absorption.
/// Step coupons are paid at surviving observations 1..=steps, never at time zero.
pub fn price_bail_in_capital_waterfall<T: Real>(
    spec: &BailInCapitalWaterfallSpec<T>,
    steps: usize,
) -> BailInCapitalWaterfallReport<T> {
    try_price_bail_in_capital_waterfall(spec, steps).expect("invalid bail-in capital waterfall")
}

/// Checked coupled pre-/post-AT1 bail-in capital waterfall pricer, rolling back any active
/// AD tape on error.
pub fn try_price_bail_in_capital_waterfall<T: Real>(
    spec: &BailInCapitalWaterfallSpec<T>,
    steps: usize,
) -> Result<BailInCapitalWaterfallReport<T>, CocoBondError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        if !(1..=200).contains(&steps) {
            return Err(CocoBondError::InvalidGrid("steps must be in 1..=200"));
        }
        require_positive_coco(
            [
                spec.initial_cet1_ratio,
                spec.cet1_vol,
                spec.risk_weighted_assets,
                spec.maturity,
                spec.at1_notional,
                spec.tier2_notional,
                spec.senior_mrel_notional,
                spec.ponv_trigger,
                spec.at1_trigger,
                spec.mda_threshold,
            ],
            "positive finite capital input required",
        )?;
        if !(spec.ponv_trigger.val() < spec.at1_trigger.val()
            && spec.at1_trigger.val() <= spec.mda_threshold.val())
        {
            return Err(CocoBondError::InvalidInput(
                "triggers must satisfy PONV < AT1 <= MDA",
            ));
        }
        require_finite_coco([spec.cet1_drift, spec.rate])?;
        require_nonnegative_coco(
            [
                spec.credit_spread,
                spec.at1_coupon_rate,
                spec.tier2_coupon_rate,
                spec.senior_mrel_coupon_rate,
            ],
            "nonnegative finite coupon or spread required",
        )?;
        for value in [
            spec.at1_recapitalization_efficiency,
            spec.at1_equity_dilution_share,
            spec.resolution_deadweight_loss_fraction,
        ] {
            if !value.all_lanes_finite() {
                return Err(CocoBondError::NonFinite);
            }
            if !(0.0..=1.0).contains(&value.val()) {
                return Err(CocoBondError::InvalidInput("fraction must be in [0, 1]"));
            }
        }
        let jump =
            spec.at1_recapitalization_efficiency * spec.at1_notional / spec.risk_weighted_assets;
        // Use the same grid for the actual and zero-efficiency solves: shielding
        // must not be an artefact of changing the interpolation grid.
        let upper = (spec.initial_cet1_ratio * 3.0)
            .max_val(spec.initial_cet1_ratio + jump * 2.0)
            .max_val(spec.at1_trigger * 3.0);
        let log_spacing = (upper / spec.ponv_trigger).ln() / 80.0;
        if !log_spacing.all_lanes_finite() {
            return Err(CocoBondError::NonFinite);
        }
        if log_spacing.val() <= 0.0 {
            return Err(CocoBondError::InvalidGrid("invalid CET1 grid range"));
        }
        let capitals: Vec<T> = (0..81)
            .map(|m| spec.ponv_trigger * (log_spacing * m as f64).exp())
            .collect();
        let value = try_bail_in_waterfall_value(
            spec,
            steps,
            &capitals,
            log_spacing,
            spec.at1_recapitalization_efficiency,
        )?;
        let baseline = try_bail_in_waterfall_value(spec, steps, &capitals, log_spacing, T::zero())?;
        let [
            at1_value,
            tier2_value,
            senior_mrel_value,
            common_equity_value,
            deadweight_loss_pv,
            at1_trigger_probability,
            ponv_trigger_probability,
        ] = value;
        let total_capital_value = at1_value + tier2_value + senior_mrel_value + common_equity_value;
        let tier2_shielding_uplift_from_at1 = tier2_value - baseline[1];
        if !total_capital_value.all_lanes_finite()
            || !tier2_shielding_uplift_from_at1.all_lanes_finite()
        {
            return Err(CocoBondError::NonFinite);
        }
        Ok(BailInCapitalWaterfallReport {
            at1_value,
            tier2_value,
            senior_mrel_value,
            common_equity_value,
            deadweight_loss_pv,
            total_capital_value,
            at1_trigger_probability,
            ponv_trigger_probability,
            tier2_shielding_uplift_from_at1,
        })
    })
}

fn bail_in_resolution<T: Real>(spec: &BailInCapitalWaterfallSpec<T>, capital: T) -> [T; 5] {
    let equity_buffer = capital * spec.risk_weighted_assets;
    let gross = spec.senior_mrel_notional + spec.tier2_notional + equity_buffer;
    let loss = spec.resolution_deadweight_loss_fraction * gross;
    let net = gross - loss;
    let senior = net.min_val(spec.senior_mrel_notional);
    let remainder = (net - senior).max_val(T::zero());
    let tier2 = match spec.allocation_rule {
        BailInAllocationRule::StatutoryAbsolutePriority => remainder.min_val(spec.tier2_notional),
        BailInAllocationRule::ProRataSubordinated => (remainder * spec.tier2_notional
            / (spec.tier2_notional + equity_buffer))
            .min_val(spec.tier2_notional),
    };
    [
        tier2,
        senior,
        (remainder - tier2).max_val(T::zero()),
        loss,
        T::one(),
    ]
}

fn bail_in_grid_value<T: Real, const N: usize>(
    values: &[[T; N]],
    capital: T,
    lower: T,
    log_spacing: T,
) -> [T; N] {
    let coordinate = (capital / lower).ln() / log_spacing;
    if coordinate.val() <= 0.0 {
        return values[0];
    }
    if coordinate.val() >= (values.len() - 1) as f64 {
        return values[values.len() - 1];
    }
    let index = coordinate.val().floor() as usize;
    let weight = coordinate - T::from_f64(index as f64);
    std::array::from_fn(|m| (T::one() - weight) * values[index][m] + weight * values[index + 1][m])
}

fn try_bail_in_waterfall_value<T: Real>(
    spec: &BailInCapitalWaterfallSpec<T>,
    steps: usize,
    capitals: &[T],
    log_spacing: T,
    efficiency: T,
) -> Result<[T; 7], CocoBondError> {
    let dt = spec.maturity / steps as f64;
    let root_dt = dt.sqrt();
    let up = (spec.cet1_vol * root_dt).exp();
    let probability = (T::from_f64(0.5)
        + (spec.cet1_drift - spec.cet1_vol * spec.cet1_vol * 0.5) * root_dt
            / (spec.cet1_vol * 2.0))
        .max_val(T::from_f64(0.05))
        .min_val(T::from_f64(0.95));
    let down_probability = T::one() - probability;
    let (_, discount) = tf_step_discounts(spec.rate, spec.credit_spread, dt);
    let coupons = [
        spec.at1_notional * spec.at1_coupon_rate * dt,
        spec.tier2_notional * spec.tier2_coupon_rate * dt,
        spec.senior_mrel_notional * spec.senior_mrel_coupon_rate * dt,
    ];
    let jump = efficiency * spec.at1_notional / spec.risk_weighted_assets;
    let friction = (T::one() - efficiency) * spec.at1_notional;
    let post_value = |values: &[[T; 5]], capital: T| {
        if capital.val() <= spec.ponv_trigger.val() {
            bail_in_resolution(spec, capital)
        } else {
            bail_in_grid_value(values, capital, spec.ponv_trigger, log_spacing)
        }
    };
    let triggered_value = |post: &[[T; 5]], capital: T| {
        let [tier2, senior, equity, loss, ponv] = post_value(post, capital + jump);
        [
            spec.at1_equity_dilution_share * equity,
            tier2,
            senior,
            (T::one() - spec.at1_equity_dilution_share) * equity,
            loss + friction,
            T::one(),
            ponv,
        ]
    };
    let alive_value = |alive: &[[T; 7]], post: &[[T; 5]], capital: T| {
        if capital.val() <= spec.at1_trigger.val() {
            triggered_value(post, capital)
        } else {
            bail_in_grid_value(alive, capital, spec.ponv_trigger, log_spacing)
        }
    };
    // Post columns: Tier 2, senior, equity pool, loss, PONV probability.
    // Alive columns: AT1, Tier 2, senior, common, loss, AT1/PONV probabilities.
    let mut post_next = vec![[T::zero(); 5]; capitals.len()];
    let mut post = post_next.clone();
    let mut alive_next = vec![[T::zero(); 7]; capitals.len()];
    let mut alive = alive_next.clone();
    for k in (0..=steps).rev() {
        for (m, &capital) in capitals.iter().enumerate() {
            post[m] = if capital.val() <= spec.ponv_trigger.val() {
                bail_in_resolution(spec, capital)
            } else {
                let mut value = if k == steps {
                    [
                        spec.tier2_notional,
                        spec.senior_mrel_notional,
                        capital * spec.risk_weighted_assets,
                        T::zero(),
                        T::zero(),
                    ]
                } else {
                    let u = post_value(&post_next, capital * up);
                    let d = post_value(&post_next, capital / up);
                    std::array::from_fn(|i| {
                        let expected = probability * u[i] + down_probability * d[i];
                        if i < 4 { discount * expected } else { expected }
                    })
                };
                if k > 0 {
                    value[0] += coupons[1];
                    value[1] += coupons[2];
                }
                value
            };
        }
        // The current post-AT1 regime must be complete before a same-date jump.
        let node = |capital: T| {
            if capital.val() <= spec.at1_trigger.val() {
                return triggered_value(&post, capital);
            }
            let mut value = if k == steps {
                [
                    spec.at1_notional,
                    spec.tier2_notional,
                    spec.senior_mrel_notional,
                    capital * spec.risk_weighted_assets,
                    T::zero(),
                    T::zero(),
                    T::zero(),
                ]
            } else {
                let u = alive_value(&alive_next, &post_next, capital * up);
                let d = alive_value(&alive_next, &post_next, capital / up);
                std::array::from_fn(|i| {
                    let expected = probability * u[i] + down_probability * d[i];
                    if i < 5 { discount * expected } else { expected }
                })
            };
            let coupon_owner = if capital.val() >= spec.mda_threshold.val() {
                0
            } else {
                3
            };
            if k > 0 {
                value[coupon_owner] += coupons[0];
                value[1] += coupons[1];
                value[2] += coupons[2];
            }
            value
        };
        if k == 0 {
            // Observe the actual initial ratio, rather than smearing a trigger
            // across its two neighbouring grid nodes.
            let root = node(spec.initial_cet1_ratio);
            if !root.iter().all(Real::all_lanes_finite) {
                return Err(CocoBondError::NonFinite);
            }
            return Ok(root);
        }
        for (m, &capital) in capitals.iter().enumerate() {
            alive[m] = node(capital);
        }
        std::mem::swap(&mut post, &mut post_next);
        std::mem::swap(&mut alive, &mut alive_next);
    }
    Err(CocoBondError::InvalidGrid("steps must be in 1..=200"))
}
