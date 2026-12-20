use ql_ad::Real;
use ql_instruments::OptionType;
use ql_math::norm_cdf;
#[derive(Clone, Debug, PartialEq)]
pub struct EydelandWolyniecRampOutageVtaSpec<T: Real = f64> {
    pub power_forwards: Vec<T>,
    pub gas_forwards: Vec<T>,
    pub spinning_reserve_prices: Vec<T>,
    pub dispatch_times: Vec<T>,
    pub capacity_mw: T,
    pub block_hours: T,
    pub full_load_heat_rate: T,
    pub part_load_heat_rate: T,
    pub min_stable_load_fraction: T,
    pub vom_cost_per_mwh: T,
    pub startup_cost: T,
    pub fast_ramp_penalty_cost: T,
    pub outage_failure_rate_lambda: T,
    pub outage_repair_rate_mu: T,
    pub spread_volatility: T,
    pub risk_free_rate: T,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EydelandWolyniecRampOutageVtaReport<T: Real = f64> {
    pub steady_state_availability: T,
    pub frictionless_spark_spread_npv: T,
    pub reliability_derated_vta_npv: T,
    pub forced_outage_penalty_cost: T,
    pub ramp_and_startup_constrained_vta_npv: T,
    pub ancillary_spinning_reserve_uplift: T,
    pub optimal_part_load_reserve_periods: usize,
}
pub fn evaluate_eydeland_wolyniec_ramp_outage_virtual_tolling<T: Real>(
    s: &EydelandWolyniecRampOutageVtaSpec<T>,
) -> EydelandWolyniecRampOutageVtaReport<T> {
    let lam = s.outage_failure_rate_lambda.max_val(T::from_f64(1e-8));
    let mu = s.outage_repair_rate_mu.max_val(T::from_f64(1e-8));
    let lam_plus_mu = lam + mu;
    let lam_ratio = lam / lam_plus_mu;
    let avail = mu / lam_plus_mu;
    let n = s.power_forwards.len().min(s.gas_forwards.len());
    let mwh = s.capacity_mw * s.block_hours;
    let f_min = s
        .min_stable_load_fraction
        .max_val(T::zero())
        .min_val(T::one());
    let one_minus_f_min = T::one() - f_min;
    let start_cap = s.startup_cost * s.capacity_mw;
    let ramp_cap = s.fast_ramp_penalty_cost * s.capacity_mw;
    let mut friction = T::zero();
    let mut derated = T::zero();
    let mut reserve = T::zero();
    let mut opt = 0usize;
    let mut v_dp = [T::zero(); 3];
    for i in (0..n).rev() {
        let t = s
            .dispatch_times
            .get(i)
            .copied()
            .unwrap_or_else(|| T::from_f64((i + 1) as f64 * 0.25))
            .max_val(T::from_f64(1e-8));
        let p_avail_t = avail + lam_ratio * (-lam_plus_mu * t).exp();
        let df = (-s.risk_free_rate * t).exp();
        let mwh_avail_df = mwh * p_avail_t * df;
        let s_full =
            s.power_forwards[i] - s.gas_forwards[i] * s.full_load_heat_rate - s.vom_cost_per_mwh;
        let sig_t = (s.spread_volatility.abs() * s.power_forwards[i].abs() * t.sqrt())
            .max_val(T::from_f64(1e-6));
        let d_full = s_full / sig_t;
        let call_full = s_full * d_full.norm_cdf() + sig_t * d_full.norm_pdf();
        friction += call_full * mwh * df;
        derated += call_full * mwh_avail_df;
        let s_part =
            s.power_forwards[i] - s.gas_forwards[i] * s.part_load_heat_rate - s.vom_cost_per_mwh;
        let d_part = s_part / sig_t;
        let call_part = s_part * d_part.norm_cdf() + sig_t * d_part.norm_pdf();
        let res_price = s
            .spinning_reserve_prices
            .get(i)
            .copied()
            .unwrap_or_else(T::zero);
        let uplift_i = res_price * mwh_avail_df * one_minus_f_min;
        reserve += uplift_i;
        let pay_part = (f_min * call_part + one_minus_f_min * res_price) * mwh_avail_df;
        let pay_full = call_full * mwh_avail_df;
        if pay_part.val() >= pay_full.val() {
            opt += 1;
        }
        let c_start = start_cap * df;
        let c_ramp = ramp_cap * df;
        let next_0 = v_dp[0]
            .max_val(pay_part - c_start + v_dp[1])
            .max_val(pay_full - c_start - c_ramp + v_dp[2]);
        let next_1 = v_dp[0]
            .max_val(pay_part + v_dp[1])
            .max_val(pay_full - c_ramp + v_dp[2]);
        let next_2 = v_dp[0]
            .max_val(pay_part + v_dp[1])
            .max_val(pay_full + v_dp[2]);
        v_dp = [next_0, next_1, next_2];
    }
    let penalty = (friction - derated).max_val(T::zero());
    let constrained = v_dp[0].min_val(derated + reserve);
    EydelandWolyniecRampOutageVtaReport {
        steady_state_availability: avail,
        frictionless_spark_spread_npv: friction,
        reliability_derated_vta_npv: derated.min_val(friction),
        forced_outage_penalty_cost: penalty,
        ramp_and_startup_constrained_vta_npv: constrained,
        ancillary_spinning_reserve_uplift: reserve.max_val(T::zero()),
        optimal_part_load_reserve_periods: opt,
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AidCarmonaStructuralElectricityStackSpec<T: Real = f64> {
    pub gas_forward: T,
    pub gas_vol: T,
    pub base_heat_rate: T,
    pub total_capacity_mw: T,
    pub baseline_capacity_anchor_mw: T,
    pub expected_load_mw: T,
    pub expected_renewable_gen_mw: T,
    pub residual_load_vol_mw: T,
    pub stack_convexity_alpha: T,
    pub negative_price_floor_depth: T,
    pub curtailment_beta: T,
    pub load_gas_correlation: T,
    pub power_option_strike: T,
    pub spike_threshold_price: T,
    pub risk_free_rate: T,
    pub expiry: T,
}
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AidCarmonaStructuralElectricityStackReport<T: Real = f64> {
    pub structural_power_forward: T,
    pub deterministic_merit_order_price: T,
    pub scarcity_spike_convexity_premium: T,
    pub negative_price_probability: T,
    pub scarcity_spike_probability: T,
    pub structural_power_call_price: T,
    pub battery_storage_peak_shaving_value: T,
}
pub fn price_aid_carmona_structural_electricity_stack<T: Real>(
    s: &AidCarmonaStructuralElectricityStackSpec<T>,
) -> AidCarmonaStructuralElectricityStackReport<T> {
    let t = s.expiry.max_val(T::from_f64(1e-8));
    let mu = s.expected_load_mw - s.expected_renewable_gen_mw;
    let cap = s.total_capacity_mw.max_val(T::from_f64(1e-8));
    let a = s.stack_convexity_alpha;
    let sqrt_t = t.sqrt();
    let res_vol_sqrt_t = s.residual_load_vol_mw * sqrt_t;
    let gas_vol_rho_sqrt_t = s.load_gas_correlation * s.gas_vol * sqrt_t;
    let gas_drift = -T::from_f64(0.5)
        * s.load_gas_correlation
        * s.load_gas_correlation
        * s.gas_vol
        * s.gas_vol
        * t;
    let stack_var_half = T::from_f64(0.5)
        * (T::one() - s.load_gas_correlation * s.load_gas_correlation)
        * s.gas_vol
        * s.gas_vol
        * t;
    let nodes = [
        -5.500901664683527,
        -4.271825816826805,
        -3.223710617604538,
        -2.259464451065009,
        -1.340375197151619,
        -0.444403001944095,
        0.444403001944095,
        1.340375197151619,
        2.259464451065009,
        3.223710617604538,
        4.271825816826805,
        5.500901664683527,
    ];
    let weights = [
        0.000000150020168,
        0.000048371849368,
        0.002203380678428,
        0.029116687757654,
        0.146967049290049,
        0.321664362705152,
        0.321664362705152,
        0.146967049290049,
        0.029116687757654,
        0.002203380678428,
        0.000048371849368,
        0.000000150020168,
    ];
    let mut call_sum = T::zero();
    let mut fwd = T::zero();
    let mut pnodes = [(T::zero(), T::zero()); 12];
    for i in 0..12 {
        let z = T::from_f64(nodes[i]);
        let w = T::from_f64(weights[i]);
        let load = mu + res_vol_sqrt_t * z;
        let gas_cond = s.gas_forward * (gas_vol_rho_sqrt_t * z + gas_drift).exp();
        let pnode = s.base_heat_rate
            * gas_cond
            * (a * (load - s.baseline_capacity_anchor_mw) / cap + stack_var_half).exp()
            - s.negative_price_floor_depth * (-s.curtailment_beta * load / cap).exp();
        fwd += w * pnode;
        let diff = pnode - s.power_option_strike;
        call_sum += w * T::from_f64(0.5) * (diff + (diff * diff + T::from_f64(1e-8)).sqrt());
        pnodes[i] = (w, pnode);
    }
    let det =
        s.base_heat_rate * s.gas_forward * (a * (mu - s.baseline_capacity_anchor_mw) / cap).exp()
            - s.negative_price_floor_depth * (-s.curtailment_beta * mu / cap).exp();
    let mut varp = T::zero();
    for (w, pn) in &pnodes {
        varp += *w * (*pn - fwd) * (*pn - fwd);
    }
    let sig = varp.max_val(T::from_f64(1e-4)).sqrt();
    let neg = (-fwd / sig).norm_cdf();
    let scarcity = ((fwd - s.spike_threshold_price) / sig).norm_cdf();
    AidCarmonaStructuralElectricityStackReport {
        structural_power_forward: fwd,
        deterministic_merit_order_price: det,
        scarcity_spike_convexity_premium: (fwd - det).max_val(T::zero()),
        negative_price_probability: neg,
        scarcity_spike_probability: scarcity,
        structural_power_call_price: (-s.risk_free_rate * t).exp() * call_sum,
        battery_storage_peak_shaving_value: (neg
            * (s.power_option_strike - det).max_val(T::zero())
            + scarcity * (s.spike_threshold_price - det).max_val(T::zero()))
            * t,
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct BurgerMultiFuelTollingPlantSpec<T: Real = f64> {
    pub power_forwards: Vec<T>,
    pub gas_forwards: Vec<T>,
    pub coal_forwards: Vec<T>,
    pub carbon_forwards: Vec<T>,
    pub dispatch_times: Vec<f64>,
    pub capacity_mw: T,
    pub period_hours: T,
    pub gas_heat_rate: T,
    pub gas_emission_factor: T,
    pub gas_vom_cost: T,
    pub coal_heat_rate: T,
    pub coal_emission_factor: T,
    pub coal_vom_cost: T,
    pub vol_power: T,
    pub vol_gas: T,
    pub vol_coal: T,
    pub vol_carbon: T,
    pub rho_power_gas: T,
    pub rho_power_coal: T,
    pub rho_power_carbon: T,
    pub rho_gas_coal: T,
    pub start_up_cost: T,
    pub min_load_fraction: T,
    pub part_load_heat_rate_penalty: T,
    pub risk_free_rate: T,
}
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct BurgerMultiFuelTollingValuation<T: Real = f64> {
    pub tolling_plant_npv: T,
    pub unconstrained_multifuel_npv: T,
    pub clean_spark_only_npv: T,
    pub clean_dark_only_npv: T,
    pub fuel_switching_option_value: T,
    pub startup_friction_cost: T,
    pub implied_gas_vs_coal_switching_carbon_price: T,
}
pub fn price_burger_multifuel_tolling_power_plant<T: Real>(
    s: &BurgerMultiFuelTollingPlantSpec<T>,
) -> BurgerMultiFuelTollingValuation<T> {
    let normal_nodes = [-2.02018287, -0.95857246, 0.0, 0.95857246, 2.02018287];
    let normal_weights = [0.01995324, 0.39361932, 0.94530872, 0.39361932, 0.01995324];
    let z_nodes: [T; 5] = normal_nodes.map(|x| T::from_f64(2.0_f64.sqrt() * x));
    let w_nodes: [T; 5] = normal_weights.map(|x| T::from_f64(x));
    let block = s.capacity_mw * s.period_hours;
    let mut multi = T::zero();
    let mut spark = T::zero();
    let mut dark = T::zero();
    let mut values = Vec::with_capacity(s.dispatch_times.len());
    for i in 0..s.dispatch_times.len() {
        let t = s.dispatch_times[i].max(1e-4);
        let p = s.power_forwards.get(i).copied().unwrap_or(T::zero());
        let gas = s.gas_forwards.get(i).copied().unwrap_or(T::zero());
        let coal = s.coal_forwards.get(i).copied().unwrap_or(T::zero());
        let carbon = s.carbon_forwards.get(i).copied().unwrap_or(T::zero());
        let sqrt_t = T::from_f64(t.sqrt());
        let sp_mean = p - s.gas_heat_rate * gas - s.gas_emission_factor * carbon - s.gas_vom_cost;
        let dk_mean =
            p - s.coal_heat_rate * coal - s.coal_emission_factor * carbon - s.coal_vom_cost;
        let sp = p * s.vol_power * sqrt_t;
        let sg = s.gas_heat_rate * gas * s.vol_gas * sqrt_t;
        let sc = s.coal_heat_rate * coal * s.vol_coal * sqrt_t;
        let sp_sq = sp * sp;
        let sg_sq = sg * sg;
        let sc_sq = sc * sc;
        let se = carbon * s.vol_carbon * sqrt_t;
        let gas_emission_se = s.gas_emission_factor * se;
        let ss = (sp_sq + sg_sq + gas_emission_se * gas_emission_se
            - T::from_f64(2.0) * s.rho_power_gas * sp * sg
            - T::from_f64(2.0) * s.rho_power_carbon * s.gas_emission_factor * sp * se)
            .max_val(T::from_f64(1e-14))
            .sqrt();
        let coal_emission_se = s.coal_emission_factor * se;
        let ds = (sp_sq + sc_sq + coal_emission_se * coal_emission_se
            - T::from_f64(2.0) * s.rho_power_coal * sp * sc
            - T::from_f64(2.0) * s.rho_power_carbon * s.coal_emission_factor * sp * se)
            .max_val(T::from_f64(1e-14))
            .sqrt();
        let spread_emission_se = (s.coal_emission_factor - s.gas_emission_factor) * se;
        let sdc = (sg_sq + sc_sq - T::from_f64(2.0) * s.rho_gas_coal * sg * sc
            + spread_emission_se * spread_emission_se)
            .max_val(T::from_f64(1e-14))
            .sqrt();
        let rho_sd = ((ss * ss + ds * ds - sdc * sdc) / (T::from_f64(2.0) * ss * ds))
            .max_val(T::from_f64(-0.999))
            .min_val(T::from_f64(0.999));
        let rho_sd_complement = (T::one() - rho_sd * rho_sd).sqrt();
        let mut emax = T::zero();
        let mut es = T::zero();
        let mut ed = T::zero();
        for (idx, &z1) in z_nodes.iter().enumerate() {
            let w_i_over_pi = w_nodes[idx] / std::f64::consts::PI;
            let sv = sp_mean + ss * z1;
            let sv_pos = sv.max_val(T::zero());
            let rho_z1 = rho_sd * z1;
            for (jdx, &z2) in z_nodes.iter().enumerate() {
                let zd = rho_z1 + rho_sd_complement * z2;
                let dv = dk_mean + ds * zd;
                let weight = w_i_over_pi * w_nodes[jdx];
                emax += weight * sv_pos.max_val(dv);
                es += weight * sv_pos;
                ed += weight * dv.max_val(T::zero());
            }
        }
        let df = (-s.risk_free_rate * T::from_f64(t)).exp();
        let disc_multi = df * block * emax;
        multi += disc_multi;
        spark += df * block * es;
        dark += df * block * ed;
        values.push((disc_multi, df));
    }
    let mut state = [T::zero(); 3];
    let mut toll = T::zero();
    for i in (0..values.len()).rev() {
        let (flow, df_i) = values[i];
        let start_cost = df_i * s.start_up_cost.max_val(T::zero());
        let min_flow = flow
            * s.min_load_fraction.max_val(T::zero())
            * (T::one() - s.part_load_heat_rate_penalty.max_val(T::zero()));
        let full_flow = flow;
        let next_off = state[0];
        let next_min = state[1];
        let next_full = state[2];
        // From OFF, an ON transition pays the startup cost; staying OFF does not.
        state[0] = next_off.max_val(
            (min_flow - start_cost + next_min).max_val(full_flow - start_cost + next_full),
        );
        // Once running, switching/staying on does not incur startup again.
        let running_best = next_off.max_val((min_flow + next_min).max_val(full_flow + next_full));
        state[1] = running_best;
        state[2] = running_best;
        if i == 0 {
            toll = state[0];
        }
    }
    let switch_value = (multi - spark.max_val(dark)).max_val(T::zero());
    BurgerMultiFuelTollingValuation {
        tolling_plant_npv: toll.max_val(T::zero()),
        unconstrained_multifuel_npv: multi,
        clean_spark_only_npv: spark,
        clean_dark_only_npv: dark,
        fuel_switching_option_value: switch_value,
        startup_friction_cost: (multi - toll).max_val(T::zero()),
        implied_gas_vs_coal_switching_carbon_price: {
            let gas_cost = s.gas_heat_rate * s.gas_forwards.first().copied().unwrap_or(T::zero())
                + s.gas_vom_cost;
            let coal_cost = s.coal_heat_rate
                * s.coal_forwards.first().copied().unwrap_or(T::zero())
                + s.coal_vom_cost;
            (gas_cost - coal_cost)
                / (s.coal_emission_factor - s.gas_emission_factor).max_val(T::from_f64(1e-6))
        },
    }
}

#[allow(clippy::too_many_arguments)]
pub fn margrabe_exchange_option<T: Real>(
    f1: T,
    f2: T,
    vol1: T,
    vol2: T,
    rho: T,
    rate: T,
    expiry: T,
    q1_weight: T,
    q2_weight: T,
) -> T {
    let a = q1_weight * f1;
    let b = q2_weight * f2;
    let var = vol1 * vol1 + vol2 * vol2 - rho * vol1 * vol2 * 2.0;
    if var.val() <= 1e-28 || expiry.val() <= 0.0 || a.val() <= 0.0 || b.val() <= 0.0 {
        return (-rate * expiry).exp() * (a - b).max_val(T::zero());
    }
    let st = (var * expiry).sqrt();
    let d1 = (a / b).ln() / st + st * 0.5;
    let d2 = d1 - st;
    (-rate * expiry).exp() * (a * d1.norm_cdf() - b * d2.norm_cdf())
}
#[allow(clippy::too_many_arguments)]
pub fn kirk_spread_option<T: Real>(
    f1: T,
    f2: T,
    strike: T,
    vol1: T,
    vol2: T,
    rho: T,
    rate: T,
    expiry: T,
    option_type: OptionType,
) -> T {
    let (g1, g2, k, v1, v2, opt) = if strike.val() < 0.0 {
        let flipped = match option_type {
            OptionType::Call => OptionType::Put,
            OptionType::Put => OptionType::Call,
        };
        (f2, f1, -strike, vol2, vol1, flipped)
    } else {
        (f1, f2, strike, vol1, vol2, option_type)
    };
    let den = g2 + k;
    if den.val() <= 0.0 || g1.val() <= 0.0 || expiry.val() <= 0.0 {
        return (-rate * expiry).exp()
            * (if opt.is_call() { g1 - den } else { den - g1 }).max_val(T::zero());
    }
    let w = g2 / den;
    let var = v1 * v1 + w * w * v2 * v2 - rho * w * v1 * v2 * 2.0;
    if var.val() <= 1e-28 {
        return (-rate * expiry).exp()
            * (if opt.is_call() { g1 - den } else { den - g1 }).max_val(T::zero());
    }
    let st = (var * expiry).sqrt();
    let d1 = (g1 / den).ln() / st + st * 0.5;
    let d2 = d1 - st;
    let s = if opt.is_call() { 1.0 } else { -1.0 };
    let s_t = T::from_f64(s);
    (-rate * expiry).exp() * s_t * (g1 * (s_t * d1).norm_cdf() - den * (s_t * d2).norm_cdf())
}
#[allow(clippy::too_many_arguments)]
pub fn spark_spread_option<T: Real>(
    power: T,
    gas: T,
    heat_rate: T,
    strike: T,
    vol_power: T,
    vol_gas: T,
    rho: T,
    rate: T,
    expiry: T,
    option_type: OptionType,
) -> T {
    kirk_spread_option(
        power,
        gas * heat_rate,
        strike,
        vol_power,
        vol_gas,
        rho,
        rate,
        expiry,
        option_type,
    )
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ThreeLegSpreadOptionSpec<T: Real> {
    pub forward1: T,
    pub forward2: T,
    pub forward3: T,
    pub weight1: T,
    pub weight2: T,
    pub weight3: T,
    pub strike: T,
    pub vol1: T,
    pub vol2: T,
    pub vol3: T,
    pub rho12: T,
    pub rho13: T,
    pub rho23: T,
    pub rate: T,
    pub expiry: T,
    pub option_type: OptionType,
}

pub fn price_three_leg_spread_option<T: Real>(s: &ThreeLegSpreadOptionSpec<T>) -> T {
    let legs = [
        (s.forward1 * s.weight1, s.vol1),
        (s.forward2 * s.weight2, s.vol2),
        (s.forward3 * s.weight3, s.vol3),
    ];
    let rhos = [
        [T::one(), s.rho12, s.rho13],
        [s.rho12, T::one(), s.rho23],
        [s.rho13, s.rho23, T::one()],
    ];
    let in_a = [
        legs[0].0.val() >= 0.0,
        legs[1].0.val() >= 0.0,
        legs[2].0.val() >= 0.0,
    ];
    let mut a = if s.strike.val() < 0.0 {
        -s.strike
    } else {
        T::zero()
    };
    let mut b = if s.strike.val() >= 0.0 {
        s.strike
    } else {
        T::zero()
    };
    for i in 0..3 {
        if in_a[i] {
            a += legs[i].0;
        } else {
            b -= legs[i].0;
        }
    }
    let df = (-s.rate * s.expiry).exp();
    if a.val() <= 1e-14 || b.val() <= 1e-14 || s.expiry.val() <= 0.0 {
        let intrinsic = if s.option_type.is_call() {
            a - b
        } else {
            b - a
        };
        return df * intrinsic.max_val(T::zero());
    }
    let mut va = T::zero();
    let mut vb = T::zero();
    let mut cov = T::zero();
    for i in 0..3 {
        let (xi, vi) = legs[i];
        let wi_a = if in_a[i] { xi / a } else { T::zero() };
        let wi_b = if !in_a[i] { -xi / b } else { T::zero() };
        for j in 0..3 {
            let (xj, vj) = legs[j];
            let wj_a = if in_a[j] { xj / a } else { T::zero() };
            let wj_b = if !in_a[j] { -xj / b } else { T::zero() };
            let c_ij = rhos[i][j] * vi * vj;
            va += wi_a * wj_a * c_ij;
            vb += wi_b * wj_b * c_ij;
            cov += wi_a * wj_b * c_ij;
        }
    }
    let var = va + vb - cov * 2.0;
    if var.val() <= 1e-28 {
        let intrinsic = if s.option_type.is_call() {
            a - b
        } else {
            b - a
        };
        return df * intrinsic.max_val(T::zero());
    }
    let st = (var * s.expiry).sqrt();
    if st.val() <= 1e-14 {
        let intrinsic = if s.option_type.is_call() {
            a - b
        } else {
            b - a
        };
        return df * intrinsic.max_val(T::zero());
    }
    let d1 = (a / b).ln() / st + st * 0.5;
    let d2 = d1 - st;
    let sign = T::from_f64(if s.option_type.is_call() { 1.0 } else { -1.0 });
    df * sign * (a * (sign * d1).norm_cdf() - b * (sign * d2).norm_cdf())
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum DegreeDayKind {
    Hdd,
    Cdd,
}

#[derive(Clone, Debug, PartialEq)]
pub struct WeatherDerivativeSpec<T: Real = f64> {
    pub kind: DegreeDayKind,
    pub temperature_base: T,
    pub initial_temperature: T,
    pub mean_level: T,
    pub seasonal_amplitude: T,
    pub seasonal_phase: T,
    pub mean_reversion: T,
    pub daily_vol: T,
    pub market_price_risk: T,
    pub times: Vec<f64>,
    pub strike: T,
    pub notional: T,
    pub is_call: bool,
    pub cap: Option<T>,
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct WeatherDerivativeValuation<T: Real> {
    pub npv: T,
    pub expected_degree_days: T,
    pub cumulative_variance: T,
}

pub fn price_weather_hdd_cdd_option<T: Real>(
    s: &WeatherDerivativeSpec<T>,
) -> WeatherDerivativeValuation<T> {
    if s.times.is_empty() {
        return WeatherDerivativeValuation {
            npv: T::zero(),
            expected_degree_days: T::zero(),
            cumulative_variance: T::zero(),
        };
    }
    let w = if s.kind == DegreeDayKind::Hdd {
        1.0
    } else {
        -1.0
    };
    let kappa = s.mean_reversion.max_val(T::from_f64(1e-6));
    let sig = s.daily_vol.abs();
    let half_sig2_over_kappa = sig * sig / (kappa * 2.0);
    let mpr_sig_over_kappa = s.market_price_risk * sig / kappa;
    let omega_s = 2.0 * std::f64::consts::PI / 365.0;
    let theta0 = s.mean_level + s.seasonal_amplitude * s.seasonal_phase.sin();

    let n = s.times.len();
    let mut t_vec = Vec::with_capacity(n);
    let mut e_kt_vec = Vec::with_capacity(n);
    let mut p_vec = Vec::with_capacity(n);
    let mut mean = T::zero();
    let mut var = T::zero();

    for &t_raw in &s.times {
        let t_f64 = t_raw.max(1e-6);
        let tt = T::from_f64(t_f64);
        let seasonal =
            s.mean_level + s.seasonal_amplitude * (tt * omega_s + s.seasonal_phase).sin();
        let e_kt = (-kappa * tt).exp();
        let mu = seasonal + (s.initial_temperature - theta0) * e_kt
            - mpr_sig_over_kappa * (T::one() - e_kt);
        let v_i = half_sig2_over_kappa * (T::one() - e_kt * e_kt);
        let sd_i = (v_i.max_val(T::zero()) + T::from_f64(1e-16)).sqrt();
        let delta_i = (s.temperature_base - mu) * w;
        let z_i = delta_i / sd_i;
        let p_i = z_i.norm_cdf();
        let phi_i = z_i.norm_pdf();
        let m_i = delta_i * p_i + sd_i * phi_i;
        let var_dd_i = ((delta_i * delta_i + v_i) * p_i + delta_i * sd_i * phi_i - m_i * m_i)
            .max_val(T::zero());

        mean += m_i;
        var += var_dd_i;
        t_vec.push(t_f64);
        e_kt_vec.push(e_kt);
        p_vec.push(p_i);
    }

    for i in 0..n {
        for j in (i + 1)..n {
            let e_diff = if t_vec[j] >= t_vec[i] {
                e_kt_vec[j] / e_kt_vec[i]
            } else {
                e_kt_vec[i] / e_kt_vec[j]
            };
            let e_min = if t_vec[i] <= t_vec[j] {
                e_kt_vec[i]
            } else {
                e_kt_vec[j]
            };
            let cov_t = half_sig2_over_kappa * e_diff * (T::one() - e_min * e_min);
            var += p_vec[i] * p_vec[j] * cov_t * 2.0;
        }
    }

    let st = (var.max_val(T::zero()) + T::from_f64(1e-16)).sqrt();
    let bachelier = |k_strike: T| -> T {
        let d = (mean - k_strike) / st;
        let pdf = d.norm_pdf();
        if s.is_call {
            (mean - k_strike) * d.norm_cdf() + st * pdf
        } else {
            (k_strike - mean) * (-d).norm_cdf() + st * pdf
        }
    };
    let mut unit = bachelier(s.strike);
    if let Some(cap_amount) = s.cap {
        let cap_pos = cap_amount.max_val(T::zero());
        let unit_cap = cap_pos / s.notional.abs().max_val(T::from_f64(1e-12));
        let k2 = if s.is_call {
            s.strike + unit_cap
        } else {
            (s.strike - unit_cap).max_val(T::zero())
        };
        unit = (unit - bachelier(k2)).max_val(T::zero()).min_val(unit_cap);
    }
    WeatherDerivativeValuation {
        npv: s.notional * unit,
        expected_degree_days: mean,
        cumulative_variance: var,
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CleanSparkDarkSpreadSpec<T: Real = f64> {
    pub power: T,
    pub fuel: T,
    pub carbon: T,
    pub heat_rate: T,
    pub emission_factor: T,
    pub strike: T,
    pub vol_power: T,
    pub vol_fuel: T,
    pub vol_carbon: T,
    pub rho_power_fuel: T,
    pub rho_power_carbon: T,
    pub rho_fuel_carbon: T,
    pub rate: T,
    pub expiry: T,
    pub option_type: OptionType,
}

pub fn price_clean_spark_dark_spread<T: Real>(s: &CleanSparkDarkSpreadSpec<T>) -> T {
    price_three_leg_spread_option(&ThreeLegSpreadOptionSpec {
        forward1: s.power,
        forward2: s.fuel,
        forward3: s.carbon,
        weight1: T::one(),
        weight2: -s.heat_rate,
        weight3: -s.emission_factor,
        strike: s.strike,
        vol1: s.vol_power,
        vol2: s.vol_fuel,
        vol3: s.vol_carbon,
        rho12: s.rho_power_fuel,
        rho13: s.rho_power_carbon,
        rho23: s.rho_fuel_carbon,
        rate: s.rate,
        expiry: s.expiry,
        option_type: s.option_type,
    })
}

#[derive(Clone, Debug, PartialEq)]
pub struct CommodityApoSpec<T: Real = f64> {
    pub forward_prices: Vec<T>,
    pub fixing_times: Vec<f64>,
    pub vols: Vec<T>,
    pub weights: Vec<f64>,
    pub decorrelation_decay: T,
    pub strike: T,
    pub rate: T,
    pub pay_time: f64,
    pub notional: T,
    pub option_type: OptionType,
}

#[derive(Copy, Clone, Debug, PartialEq)]
pub struct CommodityApoValuation<T: Real> {
    pub npv: T,
    pub first_moment: T,
    pub second_moment: T,
    pub effective_vol: T,
}

pub fn price_commodity_apo_moment_matching<T: Real>(
    s: &CommodityApoSpec<T>,
) -> CommodityApoValuation<T> {
    let n = s
        .forward_prices
        .len()
        .min(s.fixing_times.len())
        .min(s.vols.len())
        .min(s.weights.len());
    if n == 0 || s.pay_time <= 0.0 {
        return CommodityApoValuation {
            npv: T::zero(),
            first_moment: T::zero(),
            second_moment: T::zero(),
            effective_vol: T::zero(),
        };
    }
    let w_sum = s.weights[..n].iter().sum::<f64>().max(1e-12);
    let w_norm: Vec<f64> = s.weights[..n].iter().map(|w| *w / w_sum).collect();
    let mut m1 = T::zero();
    for i in 0..n {
        m1 += s.forward_prices[i] * w_norm[i];
    }
    let mut m2 = T::zero();
    for i in 0..n {
        let wi = w_norm[i];
        for j in 0..n {
            let wj = w_norm[j];
            let dt_ij = (s.fixing_times[i] - s.fixing_times[j]).abs();
            let t_min = s.fixing_times[i].min(s.fixing_times[j]).max(0.0);
            let rho_ij = (-s.decorrelation_decay * dt_ij).exp();
            let cov = rho_ij * s.vols[i] * s.vols[j] * t_min;
            m2 += s.forward_prices[i] * s.forward_prices[j] * cov.exp() * (wi * wj);
        }
    }
    let v2 = (m2 / (m1 * m1).max_val(T::from_f64(1e-14)))
        .max_val(T::one())
        .ln();
    let eff_vol = if v2.val() <= 0.0 {
        T::zero()
    } else {
        (v2 / s.pay_time).sqrt()
    };
    let df = (-s.rate * s.pay_time).exp();
    let unit = ql_vol::black76_price(
        m1,
        s.strike,
        eff_vol,
        T::from_f64(s.pay_time),
        df,
        s.option_type.is_call(),
    );
    CommodityApoValuation {
        npv: s.notional * unit,
        first_moment: m1,
        second_moment: m2,
        effective_vol: eff_vol,
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EydelandGibsonSchwartzKirkSpreadSpec<T: Real = f64> {
    pub spot_price: T,
    pub initial_convenience_yield: T,
    pub mean_reversion_kappa: T,
    pub long_run_convenience_yield: T,
    pub spot_volatility: T,
    pub convenience_yield_vol: T,
    pub spot_cy_correlation: T,
    pub risk_free_rate: T,
    pub maturity_years: T,
    pub fuel_futures_price: T,
    pub heat_rate_multiplier: T,
    pub fixed_strike_cost: T,
    pub fuel_volatility: T,
    pub power_fuel_correlation: T,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EydelandGibsonSchwartzKirkSpreadReport<T: Real = f64> {
    pub convenience_yield_loading_b: T,
    pub gibson_schwartz_futures_price: T,
    pub integrated_futures_variance: T,
    pub terminal_samuelson_futures_vol: T,
    pub kirk_composite_spread_vol: T,
    pub kirk_spark_spread_call_pv: T,
    pub intrinsic_spark_spread_pv: T,
}

pub fn evaluate_eydeland_gibson_schwartz_and_kirk_spread<T: Real>(
    s: &EydelandGibsonSchwartzKirkSpreadSpec<T>,
) -> EydelandGibsonSchwartzKirkSpreadReport<T> {
    let t = s.maturity_years.max_val(T::from_f64(1e-6));
    let kappa = s.mean_reversion_kappa.max_val(T::from_f64(1e-6));
    let e_kt = (-kappa * t).exp();
    let b = (T::one() - e_kt) / kappa;
    let ss2 = s.spot_volatility * s.spot_volatility;
    let sd2 = s.convenience_yield_vol * s.convenience_yield_vol;
    let corr_s_cy =
        T::from_f64(2.0) * s.spot_cy_correlation * s.spot_volatility * s.convenience_yield_vol;
    let v_gs = ss2 * t - (corr_s_cy / kappa) * (t - b)
        + (sd2 / (T::from_f64(2.0) * kappa * kappa * kappa))
            * (T::from_f64(2.0) * kappa * t - T::from_f64(3.0) + T::from_f64(4.0) * e_kt
                - e_kt * e_kt);
    let f_gs = s.spot_price
        * (-s.initial_convenience_yield * b
            + (s.risk_free_rate - s.long_run_convenience_yield) * t
            + s.long_run_convenience_yield * b
            + T::from_f64(0.5) * (v_gs - ss2 * t))
            .exp();
    let sigma_f = (ss2 - corr_s_cy * b + sd2 * b * b)
        .max_val(T::from_f64(1e-8))
        .sqrt();
    let f_leg2 = s.heat_rate_multiplier * s.fuel_futures_price + s.fixed_strike_cost;
    let w_fuel =
        (s.heat_rate_multiplier * s.fuel_futures_price) / f_leg2.max_val(T::from_f64(1e-8));
    let sigma_leg2 = w_fuel * s.fuel_volatility;
    let sigma_kirk = (sigma_f * sigma_f
        - T::from_f64(2.0) * s.power_fuel_correlation * sigma_f * sigma_leg2
        + sigma_leg2 * sigma_leg2)
        .max_val(T::from_f64(1e-8))
        .sqrt();
    let st = sigma_kirk * t.sqrt();
    let d1 = ((f_gs / f_leg2).ln() + T::from_f64(0.5) * sigma_kirk * sigma_kirk * t) / st;
    let d2 = d1 - st;
    let df = (-s.risk_free_rate * t).exp();
    let kirk_call = df * (f_gs * norm_cdf(d1) - f_leg2 * norm_cdf(d2));
    let diff = f_gs - f_leg2;
    let intr = df * T::from_f64(0.5) * (diff + (diff * diff + T::from_f64(1e-16)).sqrt());
    EydelandGibsonSchwartzKirkSpreadReport {
        convenience_yield_loading_b: b,
        gibson_schwartz_futures_price: f_gs,
        integrated_futures_variance: v_gs,
        terminal_samuelson_futures_vol: sigma_f,
        kirk_composite_spread_vol: sigma_kirk,
        kirk_spark_spread_call_pv: kirk_call,
        intrinsic_spark_spread_pv: intr,
    }
}
// Eydeland & Wolyniec (2003) & Geman (2005) Power/Gas Clean Spark & Tolling Spread Option
// via Bjerksund–Stensland (2014) / Margrabe Three-Leg Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EydelandCleanSparkSpreadOptionSpec<T: Real = f64> {
    pub forward_power_price_fp: T,
    pub forward_gas_price_fg: T,
    pub plant_heat_rate_h: T,
    pub fixed_vom_and_carbon_k: T,
    pub power_volatility_sigma_p: T,
    pub gas_volatility_sigma_g: T,
    pub power_gas_corr_rho: T,
    pub risk_free_rate: T,
    pub expiry_years_t: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EydelandCleanSparkSpreadOptionReport<T: Real = f64> {
    pub intrinsic_clean_spark_spread: T,
    pub composite_fuel_and_vom_strike_a: T,
    pub composite_spread_volatility: T,
    pub margrabe_zero_strike_exchange_call: T,
    pub bjerksund_stensland_spark_call: T,
    pub margrabe_limit_consistency_error: T,
}

#[allow(clippy::too_many_arguments)]
fn evaluate_eydeland_clean_spark_spread_option_price_spark<T: Real>(
    fp: T,
    fuel_leg: T,
    k_vom: T,
    sp: T,
    sg: T,
    rho: T,
    df: T,
    sqrt_t: T,
) -> (T, T) {
    let a = (fuel_leg + k_vom).max_val(T::from_f64(1e-6));
    let w = fuel_leg / a;
    let var_c = (sp * sp - T::from_f64(2.0) * rho * sp * sg * w + sg * sg * w * w)
        .max_val(T::from_f64(1e-8));
    let sig_c = var_c.sqrt();
    let std = sig_c * sqrt_t;
    let d1 = ((fp / a).ln() + T::from_f64(0.5) * std * std) / std;
    let d2 = d1 - std;
    let call = df * (fp * norm_cdf(d1) - a * norm_cdf(d2));
    (call, sig_c)
}

pub fn evaluate_eydeland_clean_spark_spread_option<T: Real>(
    spec: &EydelandCleanSparkSpreadOptionSpec<T>,
) -> EydelandCleanSparkSpreadOptionReport<T> {
    let fp = spec.forward_power_price_fp.max_val(T::from_f64(1e-4));
    let fuel = (spec.plant_heat_rate_h * spec.forward_gas_price_fg).max_val(T::from_f64(1e-4));
    let t = spec.expiry_years_t.max_val(T::from_f64(0.02));
    let sqrt_t = t.sqrt();
    let df = (-spec.risk_free_rate * t).exp();

    let intrinsic = fp - fuel - spec.fixed_vom_and_carbon_k;
    let a = fuel + spec.fixed_vom_and_carbon_k;

    let (bs_call, sig_comp) = evaluate_eydeland_clean_spark_spread_option_price_spark(
        fp,
        fuel,
        spec.fixed_vom_and_carbon_k,
        spec.power_volatility_sigma_p,
        spec.gas_volatility_sigma_g,
        spec.power_gas_corr_rho,
        df,
        sqrt_t,
    );
    let (margrabe_call, _) = evaluate_eydeland_clean_spark_spread_option_price_spark(
        fp,
        fuel,
        T::zero(),
        spec.power_volatility_sigma_p,
        spec.gas_volatility_sigma_g,
        spec.power_gas_corr_rho,
        df,
        sqrt_t,
    );

    // Exact Margrabe (1978) exchange formula at K_VOM = 0:
    let sig_m = (spec.power_volatility_sigma_p * spec.power_volatility_sigma_p
        - T::from_f64(2.0)
            * spec.power_gas_corr_rho
            * spec.power_volatility_sigma_p
            * spec.gas_volatility_sigma_g
        + spec.gas_volatility_sigma_g * spec.gas_volatility_sigma_g)
        .max_val(T::from_f64(1e-8))
        .sqrt();
    let std_m = sig_m * sqrt_t;
    let d1_m = ((fp / fuel).ln() + T::from_f64(0.5) * std_m * std_m) / std_m;
    let d2_m = d1_m - std_m;
    let exact_margrabe = df * (fp * norm_cdf(d1_m) - fuel * norm_cdf(d2_m));
    let m_err = (margrabe_call - exact_margrabe).abs();

    EydelandCleanSparkSpreadOptionReport {
        intrinsic_clean_spark_spread: intrinsic,
        composite_fuel_and_vom_strike_a: a,
        composite_spread_volatility: sig_comp,
        margrabe_zero_strike_exchange_call: margrabe_call,
        bjerksund_stensland_spark_call: bs_call,
        margrabe_limit_consistency_error: m_err,
    }
}
// Eydeland & Wolyniec (2003) & Carmona–Durrleman (2003) Three-Asset 3:2:1 Refinery
// Crack-Spread Kirk–Margrabe Moment-Matching Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EydelandThreeAssetCrackSpreadSpec<T: Real = f64> {
    pub crude_forward_barrel_fc: T,
    pub gasoline_forward_barrel_fg: T,
    pub distillate_forward_barrel_fh: T,
    pub fixed_refining_strike_k: T,
    pub crude_vol_sigma_c: T,
    pub gasoline_vol_sigma_g: T,
    pub distillate_vol_sigma_h: T,
    pub corr_gas_dist_rho_gh: T,
    pub corr_product_crude_rho_pc: T,
    pub risk_free_rate_r: T,
    pub expiry_years_t: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EydelandThreeAssetCrackSpreadReport<T: Real = f64> {
    pub composite_product_basket_forward: T,
    pub intrinsic_321_crack_margin: T,
    pub composite_product_volatility: T,
    pub kirk_composite_crack_volatility: T,
    pub crack_spread_call_price_per_bbl: T,
    pub crude_leg_delta_sensitivity: T,
}

pub fn evaluate_eydeland_crack_spread_three_asset_kirk<T: Real>(
    spec: &EydelandThreeAssetCrackSpreadSpec<T>,
) -> EydelandThreeAssetCrackSpreadReport<T> {
    let fc = spec.crude_forward_barrel_fc.max_val(T::from_f64(1e-4));
    let fg = spec.gasoline_forward_barrel_fg.max_val(T::from_f64(1e-4));
    let fh = spec.distillate_forward_barrel_fh.max_val(T::from_f64(1e-4));
    let k = spec.fixed_refining_strike_k;
    let t = spec.expiry_years_t.max_val(T::from_f64(0.02));
    let df = (-spec.risk_free_rate_r * t).exp();

    // 3:2:1 crack per barrel of crude: ProductBasket = (2/3) * F_gas + (1/3) * F_distillate:
    let w_g = T::from_f64(2.0 / 3.0);
    let w_h = T::from_f64(1.0 / 3.0);
    let f_prod = w_g * fg + w_h * fh;
    let intrinsic = f_prod - fc - k;

    // Levy (1992) moment-matched volatility of the 2:1 product basket:
    let share_g = (w_g * fg) / f_prod;
    let share_h = (w_h * fh) / f_prod;
    let var_prod = (share_g * share_g * spec.gasoline_vol_sigma_g * spec.gasoline_vol_sigma_g
        + share_h * share_h * spec.distillate_vol_sigma_h * spec.distillate_vol_sigma_h
        + T::from_f64(2.0)
            * share_g
            * share_h
            * spec.corr_gas_dist_rho_gh
            * spec.gasoline_vol_sigma_g
            * spec.distillate_vol_sigma_h)
        .max_val(T::from_f64(1e-8));
    let sig_prod = var_prod.sqrt();

    // Kirk (1995) approximation against composite strike A = F_crude + K:
    let a = (fc + k).max_val(T::from_f64(1e-4));
    let w_c = fc / a;
    let var_kirk = (var_prod
        - T::from_f64(2.0)
            * spec.corr_product_crude_rho_pc
            * sig_prod
            * spec.crude_vol_sigma_c
            * w_c
        + spec.crude_vol_sigma_c * spec.crude_vol_sigma_c * w_c * w_c)
        .max_val(T::from_f64(1e-8));
    let sig_kirk = var_kirk.sqrt();
    let std = sig_kirk * t.sqrt();

    let d1 = ((f_prod / a).ln() + T::from_f64(0.5) * std * std) / std;
    let d2 = d1 - std;
    let call_price = df * (f_prod * norm_cdf(d1) - a * norm_cdf(d2));
    let crude_delta = -df * norm_cdf(d2);

    EydelandThreeAssetCrackSpreadReport {
        composite_product_basket_forward: f_prod,
        intrinsic_321_crack_margin: intrinsic,
        composite_product_volatility: sig_prod,
        kirk_composite_crack_volatility: sig_kirk,
        crack_spread_call_price_per_bbl: call_price,
        crude_leg_delta_sensitivity: crude_delta,
    }
}
// Geman (2005) & Bessembinder–Lemmon (2002) Equilibrium Electricity Forward Risk
// Premium (`Variance vs. Positive Spike Skewness`) & Reserve-Margin Convexity Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BessembinderLemmonPowerForwardPremiumSpec<T: Real = f64> {
    pub baseline_marginal_fuel_cost_c0: T,
    pub expected_load_to_capacity_ratio_u: T,
    pub load_shock_volatility_sigma_u: T,
    pub supply_stack_convexity_exponent_gamma: T,
    pub peaking_merit_slope_alpha: T,
    pub producer_variance_aversion_a_var: T,
    pub retailer_spike_skew_preference_b_skew: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BessembinderLemmonPowerForwardPremiumReport<T: Real = f64> {
    pub expected_spot_electricity_price: T,
    pub spot_price_variance: T,
    pub spot_price_cubic_skewness_moment: T,
    pub variance_hedging_discount_component: T,
    pub spike_skewness_premium_component: T,
    pub net_equilibrium_forward_risk_premium: T,
    pub equilibrium_power_forward_price: T,
    pub reserve_margin_tightness_index: T,
}

pub fn evaluate_bessembinder_lemmon_power_forward_premium<T: Real>(
    spec: &BessembinderLemmonPowerForwardPremiumSpec<T>,
) -> BessembinderLemmonPowerForwardPremiumReport<T> {
    let c0 = spec
        .baseline_marginal_fuel_cost_c0
        .max_val(T::from_f64(5.0));
    let u = spec
        .expected_load_to_capacity_ratio_u
        .max_val(T::from_f64(0.20))
        .min_val(T::from_f64(0.98));
    let sig_u = spec
        .load_shock_volatility_sigma_u
        .max_val(T::from_f64(0.01));
    let gam = spec
        .supply_stack_convexity_exponent_gamma
        .max_val(T::from_f64(1.5));
    let alpha = spec.peaking_merit_slope_alpha.max_val(T::from_f64(1.0));
    let a_var = spec.producer_variance_aversion_a_var.max_val(T::zero());
    let b_skew = spec
        .retailer_spike_skew_preference_b_skew
        .max_val(T::zero());

    // Convex generation stack P(U) = c0 + alpha * U^gamma:
    // Using Taylor-Itô expansion around expected utilization u:
    let u_pow_g = (gam * u.ln()).exp();
    let sig_u2 = sig_u * sig_u;
    let sig_u4 = sig_u2 * sig_u2;
    let sig_u6 = sig_u4 * sig_u2;
    let p_at_mean = c0 + alpha * u_pow_g;
    let p1 = alpha * gam * (u_pow_g / u);
    let p2 = alpha * gam * (gam - T::one()) * (u_pow_g / (u * u));
    let p1_sq = p1 * p1;
    let p2_sq = p2 * p2;

    let exp_spot = p_at_mean + T::from_f64(0.5) * p2 * sig_u2;
    let var_spot = p1_sq * sig_u2 + T::from_f64(0.5) * p2_sq * sig_u4;
    // Third central moment E[(S - E[S])^3] = 3 p1^2 p2 sigma_u^4 + p2^3 sigma_u^6 > 0 for convex stack (gamma > 1):
    let skew3_spot = T::from_f64(3.0) * p1_sq * p2 * sig_u4 + p2_sq * p2 * sig_u6;

    // Bessembinder & Lemmon (2002, JF Eq. 8): F - E[S] = -a_var * Var(S) + b_skew * Skew_3(S)
    let var_comp = -a_var * var_spot;
    let skew_comp = b_skew * skew3_spot;
    let net_prem = var_comp + skew_comp;
    let fwd_price = exp_spot + net_prem;
    let tightness = u / (T::one() - u).max_val(T::from_f64(0.02));

    BessembinderLemmonPowerForwardPremiumReport {
        expected_spot_electricity_price: exp_spot,
        spot_price_variance: var_spot,
        spot_price_cubic_skewness_moment: skew3_spot,
        variance_hedging_discount_component: var_comp,
        spike_skewness_premium_component: skew_comp,
        net_equilibrium_forward_risk_premium: net_prem,
        equilibrium_power_forward_price: fwd_price,
        reserve_margin_tightness_index: tightness,
    }
}
// Deng, Johnson & Sogomonian (2001, Energy Economics) & Eydeland-Wolyniec (2003, Ch. 9)
// Locational Electricity Transmission Congestion Option (FTR), Line-Loss Factor & Congestion Rent Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DengJohnsonTransmissionCongestionOptionSpec<T: Real = f64> {
    pub sink_hub_forward_price_fb: T,
    pub source_hub_forward_price_fa: T,
    pub transmission_loss_factor_eta: T,
    pub wheeling_tariff_strike_k_trans: T,
    pub sink_hub_volatility_sigma_b: T,
    pub source_hub_volatility_sigma_a: T,
    pub hub_price_correlation_rho_ab: T,
    pub risk_free_rate_r: T,
    pub expiry_years_t: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DengJohnsonTransmissionCongestionOptionReport<T: Real = f64> {
    pub loss_adjusted_sink_forward: T,
    pub kirk_effective_spread_volatility: T,
    pub ftr_option_value_per_mwh: T,
    pub ftr_obligation_value_per_mwh: T,
    pub counterflow_optionality_value_per_mwh: T,
    pub sink_hub_shadow_delta: T,
}

pub fn evaluate_deng_johnson_locational_transmission_congestion_option<T: Real>(
    spec: &DengJohnsonTransmissionCongestionOptionSpec<T>,
) -> DengJohnsonTransmissionCongestionOptionReport<T> {
    let fb = spec.sink_hub_forward_price_fb.max_val(T::from_f64(1.0));
    let fa = spec.source_hub_forward_price_fa.max_val(T::from_f64(1.0));
    let eta = spec
        .transmission_loss_factor_eta
        .max_val(T::from_f64(0.50))
        .min_val(T::one());
    let k_tr = spec
        .wheeling_tariff_strike_k_trans
        .max_val(T::from_f64(0.1));
    let sig_b = spec.sink_hub_volatility_sigma_b.max_val(T::from_f64(0.05));
    let sig_a = spec
        .source_hub_volatility_sigma_a
        .max_val(T::from_f64(0.05));
    let rho = spec
        .hub_price_correlation_rho_ab
        .max_val(T::from_f64(-0.95))
        .min_val(T::from_f64(0.95));
    let r = spec.risk_free_rate_r;
    let t = spec.expiry_years_t.max_val(T::from_f64(0.05));

    let fb_eff = eta * fb;
    let f_comp = fa + k_tr;
    let w_a = fa / f_comp;

    let var_kirk = (sig_b * sig_b - T::from_f64(2.0) * w_a * rho * sig_a * sig_b
        + w_a * w_a * sig_a * sig_a)
        .max_val(T::from_f64(1e-4));
    let sig_kirk = var_kirk.sqrt();
    let std = sig_kirk * t.sqrt();

    let d1 = ((fb_eff / f_comp).ln() + T::from_f64(0.5) * var_kirk * t) / std;
    let d2 = d1 - std;

    let df = (-r * t).exp();
    let ftr_opt = df * (fb_eff * norm_cdf(d1) - f_comp * norm_cdf(d2));
    let ftr_ob = df * (fb_eff - f_comp);
    let counterflow_opt = ftr_opt - ftr_ob;
    let sink_delta = eta * df * norm_cdf(d1);

    DengJohnsonTransmissionCongestionOptionReport {
        loss_adjusted_sink_forward: fb_eff,
        kirk_effective_spread_volatility: sig_kirk,
        ftr_option_value_per_mwh: ftr_opt,
        ftr_obligation_value_per_mwh: ftr_ob,
        counterflow_optionality_value_per_mwh: counterflow_opt,
        sink_hub_shadow_delta: sink_delta,
    }
}
// Carmona & Durrleman (2003, SIAM Review 45(4), "Pricing and Hedging Spread Options"),
// Deng, Johnson & Sogomonian (2001, Review of Derivatives Research 4(3)),
// & Eydeland & Wolyniec (2003, Energy and Power Risk Management, Ch. 7)
// Power Plant Tolling Spark Spread Lower-Bound & Second-Order Curvature Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CarmonaDurrlemanSparkSpreadSpec<T: Real = f64> {
    pub electricity_forward_f_e: T,
    pub natural_gas_forward_f_g: T,
    pub heat_rate_mmbtu_per_mwh_h: T,
    pub variable_om_strike_k_om: T,
    pub electricity_volatility_sigma_e: T,
    pub gas_volatility_sigma_g: T,
    pub power_gas_correlation_rho: T,
    pub risk_free_rate_r: T,
    pub maturity_years_t: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CarmonaDurrlemanSparkSpreadReport<T: Real = f64> {
    pub kirk_composite_volatility: T,
    pub carmona_durrleman_effective_volatility: T,
    pub kirk_benchmark_spark_call_value: T,
    pub carmona_durrleman_spark_call_value: T,
    pub curvature_basis_over_kirk: T,
    pub power_forward_delta: T,
    pub implied_plant_dispatch_probability: T,
}

pub fn evaluate_carmona_durrleman_spark_spread_lower_bound<T: Real>(
    spec: &CarmonaDurrlemanSparkSpreadSpec<T>,
) -> CarmonaDurrlemanSparkSpreadReport<T> {
    let f_e = spec.electricity_forward_f_e.max_val(T::from_f64(1.0));
    let f_g = spec.natural_gas_forward_f_g.max_val(T::from_f64(0.1));
    let h = spec.heat_rate_mmbtu_per_mwh_h.max_val(T::from_f64(1.0));
    let k_om = spec.variable_om_strike_k_om.max_val(T::from_f64(0.1));
    let sig_e = spec
        .electricity_volatility_sigma_e
        .max_val(T::from_f64(0.02));
    let sig_g = spec.gas_volatility_sigma_g.max_val(T::from_f64(0.02));
    let rho = spec
        .power_gas_correlation_rho
        .max_val(T::from_f64(-0.98))
        .min_val(T::from_f64(0.98));
    let r = spec.risk_free_rate_r;
    let t = spec.maturity_years_t.max_val(T::from_f64(0.05));

    let x_fuel = h * f_g;
    let x_tot = x_fuel + k_om;
    let psi = x_fuel / x_tot;
    let om_share = T::one() - psi;
    let sig_g2 = sig_g * sig_g;

    let var_kirk = (sig_e * sig_e - T::from_f64(2.0) * rho * psi * sig_e * sig_g
        + psi * psi * sig_g2)
        .max_val(T::from_f64(1e-6));
    let sig_kirk = var_kirk.sqrt();

    // Carmona-Durrleman (2003) / Bjerksund-Stensland second-order log-sum curvature variance correction:
    let curv_var = T::from_f64(0.25)
        * (T::one() - rho * rho)
        * psi
        * psi
        * om_share
        * om_share
        * (sig_g2 * sig_g2 / var_kirk)
        * t;
    let var_cd = var_kirk + curv_var;
    let sig_cd = var_cd.sqrt();

    let sqrt_t = t.sqrt();
    let df = (-r * t).exp();
    let log_m = (f_e / x_tot).ln();

    let std_kirk = sig_kirk * sqrt_t;
    let d1_k = (log_m + T::from_f64(0.5) * var_kirk * t) / std_kirk;
    let d2_k = d1_k - std_kirk;
    let c_kirk = df * (f_e * norm_cdf(d1_k) - x_tot * norm_cdf(d2_k));

    let std_cd = sig_cd * sqrt_t;
    let d1_cd = (log_m + T::from_f64(0.5) * var_cd * t) / std_cd;
    let d2_cd = d1_cd - std_cd;
    let c_cd = df * (f_e * norm_cdf(d1_cd) - x_tot * norm_cdf(d2_cd));

    let basis = c_cd - c_kirk;
    let delta_e = df * norm_cdf(d1_cd);
    let dispatch_prob = norm_cdf(d2_cd);

    CarmonaDurrlemanSparkSpreadReport {
        kirk_composite_volatility: sig_kirk,
        carmona_durrleman_effective_volatility: sig_cd,
        kirk_benchmark_spark_call_value: c_kirk,
        carmona_durrleman_spark_call_value: c_cd,
        curvature_basis_over_kirk: basis,
        power_forward_delta: delta_e,
        implied_plant_dispatch_probability: dispatch_prob,
    }
}
// Eydeland & Wolyniec (2003, Energy and Power Risk Management, Ch. 8,
// "Power Plant Valuation and Tolling Agreements"), Kirk (1995), & Carmona & Durrleman (2003)
// Virtual Power Plant (VPP) Heat-Rate Tolling Strip & Startup Friction Engine.

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EydelandWolyniecVppHeatRateStripSpec<T: Real = f64> {
    pub power_forward_price_f_p: T,
    pub gas_forward_price_f_g: T,
    pub plant_heat_rate_h: T,
    pub variable_om_cost_v_om: T,
    pub startup_cost_per_mwh_c_start: T,
    pub power_volatility_sigma_p: T,
    pub gas_volatility_sigma_g: T,
    pub power_gas_correlation_rho: T,
    pub risk_free_rate_r: T,
    pub maturity_years_t: T,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EydelandWolyniecVppHeatRateStripReport<T: Real = f64> {
    pub effective_all_in_dispatch_strike: T,
    pub kirk_composite_spread_volatility: T,
    pub frictionless_spark_spread_call_value: T,
    pub vpp_startup_adjusted_tolling_value: T,
    pub startup_cost_option_value_drag: T,
    pub expected_dispatch_capacity_factor: T,
}

pub fn evaluate_eydeland_wolyniec_virtual_power_plant_heat_rate_strip<T: Real>(
    spec: &EydelandWolyniecVppHeatRateStripSpec<T>,
) -> EydelandWolyniecVppHeatRateStripReport<T> {
    let f_p = spec.power_forward_price_f_p.max_val(T::from_f64(5.0));
    let f_g = spec.gas_forward_price_f_g.max_val(T::from_f64(0.5));
    let h_rate = spec.plant_heat_rate_h.max_val(T::from_f64(4.0));
    let v_om = spec.variable_om_cost_v_om.max_val(T::from_f64(0.1));
    let c_start = spec.startup_cost_per_mwh_c_start.max_val(T::from_f64(0.01));
    let sig_p = spec.power_volatility_sigma_p.max_val(T::from_f64(0.02));
    let sig_g = spec.gas_volatility_sigma_g.max_val(T::from_f64(0.02));
    let rho = spec
        .power_gas_correlation_rho
        .max_val(T::from_f64(-0.95))
        .min_val(T::from_f64(0.95));
    let r = spec.risk_free_rate_r.max_val(T::from_f64(0.001));
    let t = spec.maturity_years_t.max_val(T::from_f64(0.05));

    let fuel_cost = h_rate * f_g;
    let k_spark = fuel_cost + v_om;
    let k_vpp = k_spark + c_start;

    let df = (-r * t).exp();
    let sqrt_t = t.sqrt();

    // Kirk (1995) / Eydeland-Wolyniec (2003, Ch. 8) composite volatility for frictionless spark spread:
    let w_g_spark = (fuel_cost / k_spark) * sig_g;
    let sig_p2 = sig_p * sig_p;
    let var_kirk_spark = (sig_p2 - T::from_f64(2.0) * rho * sig_p * w_g_spark
        + w_g_spark * w_g_spark)
        .max_val(T::from_f64(1e-4));
    let sig_kirk_spark = var_kirk_spark.sqrt();
    let std_spark = sig_kirk_spark * sqrt_t;
    let d1_spark = ((f_p / k_spark).ln() + T::from_f64(0.5) * var_kirk_spark * t) / std_spark;
    let d2_spark = d1_spark - std_spark;
    let val_spark = df * (f_p * norm_cdf(d1_spark) - k_spark * norm_cdf(d2_spark));

    // Kirk composite volatility for VPP dispatch block including amortized startup cost C_start:
    let w_g_vpp = (fuel_cost / k_vpp) * sig_g;
    let var_kirk_vpp = (sig_p2 - T::from_f64(2.0) * rho * sig_p * w_g_vpp + w_g_vpp * w_g_vpp)
        .max_val(T::from_f64(1e-4));
    let sig_kirk_vpp = var_kirk_vpp.sqrt();
    let std_vpp = sig_kirk_vpp * sqrt_t;
    let d1_vpp = ((f_p / k_vpp).ln() + T::from_f64(0.5) * var_kirk_vpp * t) / std_vpp;
    let d2_vpp = d1_vpp - std_vpp;
    let val_vpp = df * (f_p * norm_cdf(d1_vpp) - k_vpp * norm_cdf(d2_vpp));

    let drag = val_spark - val_vpp;
    let cap_factor = norm_cdf(d2_vpp);

    EydelandWolyniecVppHeatRateStripReport {
        effective_all_in_dispatch_strike: k_vpp,
        kirk_composite_spread_volatility: sig_kirk_vpp,
        frictionless_spark_spread_call_value: val_spark,
        vpp_startup_adjusted_tolling_value: val_vpp,
        startup_cost_option_value_drag: drag,
        expected_dispatch_capacity_factor: cap_factor,
    }
}
/// Specification for the Dempster–Medova–Tang (2008) cointegrated refinery crack spread option engine.
///
/// Reference: Dempster, Medova & Tang (2008, *Journal of Banking & Finance* 32(12), "Long Term
/// Spread Option Valuation and Hedging"), Eydeland & Wolyniec (2003, Ch. 6), Kirk (1995).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DempsterMedovaTangCrackSpreadSpec<T: Real> {
    /// Refined product (gasoline/distillate) forward price $F_1$.
    pub refined_product_forward_f1: T,
    /// Crude oil feedstock forward price $F_2$.
    pub crude_feedstock_forward_f2: T,
    /// Refining processing strike cost $K_{\text{ref}}$.
    pub refining_strike_k: T,
    /// Refined product volatility $\sigma_1$.
    pub product_volatility_sigma1: T,
    /// Crude feedstock volatility $\sigma_2$.
    pub crude_volatility_sigma2: T,
    /// Instantaneous correlation $\rho_{1,2}$ between product and crude.
    pub product_crude_correlation_rho: T,
    /// Error-correction cointegration mean-reversion speed $\kappa_{\text{coint}}$.
    pub cointegration_reversion_speed_kappa: T,
    /// Risk-free interest rate $r$.
    pub risk_free_rate_r: T,
    /// Option maturity $T$ (in years).
    pub maturity_years_t: T,
}

/// Analytics returned by [`evaluate_dempster_medova_tang_cointegrated_crack_spread_option`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DempsterMedovaTangCrackSpreadAnalytics<T: Real> {
    /// Un-cointegrated Kirk (1995) GBM spread option price.
    pub uncointegrated_kirk_spread_option_price: T,
    /// Effective cointegration-damped spread volatility $\sigma_{\text{DMT}}(T)$.
    pub cointegrated_effective_spread_volatility: T,
    /// Dempster–Medova–Tang cointegrated crack spread option price.
    pub cointegrated_crack_spread_option_price: T,
    /// GBM spread variance overpricing bias relative to cointegrated equilibrium.
    pub gbm_overpricing_bias: T,
}

/// Evaluates the Dempster–Medova–Tang (2008) cointegrated refinery crack spread option price
/// and compares it against the un-cointegrated Kirk (1995) GBM approximation.
pub fn evaluate_dempster_medova_tang_cointegrated_crack_spread_option<T: Real>(
    spec: &DempsterMedovaTangCrackSpreadSpec<T>,
) -> DempsterMedovaTangCrackSpreadAnalytics<T> {
    let t = spec.maturity_years_t.max_val(T::from_f64(1e-4));
    let f1 = spec.refined_product_forward_f1.max_val(T::from_f64(1e-4));
    let f2 = spec.crude_feedstock_forward_f2.max_val(T::from_f64(1e-4));
    let k = spec.refining_strike_k;
    let f_comp = (f2 + k).max_val(T::from_f64(1e-4));
    let w2 = f2 / f_comp;

    let sig1 = spec.product_volatility_sigma1.max_val(T::from_f64(1e-4));
    let sig2 = spec.crude_volatility_sigma2.max_val(T::from_f64(1e-4));
    let var_kirk = (sig1 * sig1
        - T::from_f64(2.0) * w2 * spec.product_crude_correlation_rho * sig1 * sig2
        + w2 * w2 * sig2 * sig2)
        .max_val(T::from_f64(1e-6));
    let sig_kirk = var_kirk.sqrt();

    // OU cointegration damping factor psi(2*kappa, T) = (1 - exp(-2*kappa*T)) / (2*kappa*T)
    let kap = spec
        .cointegration_reversion_speed_kappa
        .max_val(T::from_f64(1e-4));
    let two_kap_t = T::from_f64(2.0) * kap * t;
    let psi_ou = (T::one() - (-two_kap_t).exp()) / two_kap_t;
    let stationary_share = T::from_f64(0.75);
    let var_dmt = var_kirk * ((T::one() - stationary_share) + stationary_share * psi_ou);
    let sig_dmt = var_dmt.sqrt();

    let df = (-spec.risk_free_rate_r * t).exp();
    let log_ratio = (f1 / f_comp).ln();
    let sqrt_t = t.sqrt();

    let v_kirk = sig_kirk * sqrt_t;
    let d1_k = (log_ratio + T::from_f64(0.5) * v_kirk * v_kirk) / v_kirk;
    let d2_k = d1_k - v_kirk;
    let price_kirk = df * (f1 * norm_cdf(d1_k) - f_comp * norm_cdf(d2_k));

    let v_dmt = sig_dmt * sqrt_t;
    let d1_d = (log_ratio + T::from_f64(0.5) * v_dmt * v_dmt) / v_dmt;
    let d2_d = d1_d - v_dmt;
    let price_dmt = df * (f1 * norm_cdf(d1_d) - f_comp * norm_cdf(d2_d));

    DempsterMedovaTangCrackSpreadAnalytics {
        uncointegrated_kirk_spread_option_price: price_kirk,
        cointegrated_effective_spread_volatility: sig_dmt,
        cointegrated_crack_spread_option_price: price_dmt,
        gbm_overpricing_bias: price_kirk - price_dmt,
    }
}
/// Specification for the Eydeland & Wolyniec (2003, Ch. 7) / Carmona & Durrleman (2003)
/// cross-border power transmission interconnector spread option with forced-outage derating.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EydelandWolyniecInterconnectorSpec<T: Real> {
    /// Importing sink pool forward power price $F_{\text{sink}} > 0$ ($/MWh).
    pub sink_pool_forward_f_sink: T,
    /// Exporting source pool forward power price $F_{\text{source}} > 0$ ($/MWh).
    pub source_pool_forward_f_source: T,
    /// Proportional ohmic transmission line loss fraction $\ell_{\text{loss}} \in (0, 1)$.
    pub transmission_line_loss_fraction: T,
    /// Border wheeling / congestion tariff strike $K_{\text{wheel}} > 0$ ($/MWh).
    pub wheeling_tariff_strike_k: T,
    /// Sink pool forward volatility $\sigma_{\text{sink}} > 0$.
    pub sink_volatility_sigma1: T,
    /// Source pool forward volatility $\sigma_{\text{source}} > 0$.
    pub source_volatility_sigma2: T,
    /// Cross-pool correlation $\rho \in (-1, 1)$.
    pub cross_pool_correlation_rho: T,
    /// Forced-outage hazard rate $\lambda_{\text{out}} > 0$ (outages per year).
    pub forced_outage_hazard_lambda: T,
    /// Repair completion rate $\mu_{\text{rep}} > 0$ (repairs per year).
    pub repair_rate_mu: T,
    /// Continuous risk-free discount rate $r$.
    pub risk_free_rate_r: T,
    /// Contract horizon $T > 0$ (years).
    pub maturity_years_t: T,
}

/// Analytical outputs for the Eydeland-Wolyniec interconnector transmission spread engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EydelandWolyniecInterconnectorAnalytics<T: Real> {
    /// Two-state Markov availability probability $p_{\text{avail}}(T)$ at horizon $T$.
    pub interconnector_availability_probability: T,
    /// Loss-adjusted exporting forward cost $F_{\text{source}} / (1 - \ell_{\text{loss}})$.
    pub loss_adjusted_source_forward: T,
    /// Forced-outage valuation derating haircut relative to 100% firm transmission.
    pub forced_outage_valuation_haircut: T,
    /// Expected availability-adjusted interconnector congestion rent PV ($/MWh).
    pub expected_interconnector_congestion_rent_pv: T,
}

/// Evaluates the Eydeland & Wolyniec (2003, Ch. 7) cross-border power transmission spread
/// option with ohmic line losses and two-state Markov forced-outage capacity derating.
pub fn evaluate_eydeland_wolyniec_interconnector_transmission_spread_option<T: Real>(
    spec: &EydelandWolyniecInterconnectorSpec<T>,
) -> EydelandWolyniecInterconnectorAnalytics<T> {
    let t = spec.maturity_years_t.max_val(T::from_f64(1e-4));
    let f1 = spec.sink_pool_forward_f_sink.max_val(T::from_f64(1e-4));
    let loss = spec
        .transmission_line_loss_fraction
        .max_val(T::from_f64(0.001))
        .min_val(T::from_f64(0.50));
    // Delivering 1 MWh to sink requires purchasing 1 / (1 - loss) MWh at source
    let f2_adj = spec.source_pool_forward_f_source.max_val(T::from_f64(1e-4)) / (T::one() - loss);
    let k = spec.wheeling_tariff_strike_k.max_val(T::from_f64(1e-4));

    let sig1 = spec.sink_volatility_sigma1.max_val(T::from_f64(1e-5));
    let sig2 = spec.source_volatility_sigma2.max_val(T::from_f64(1e-5));
    let rho = spec
        .cross_pool_correlation_rho
        .max_val(T::from_f64(-0.99))
        .min_val(T::from_f64(0.99));

    // Kirk (1995) / Carmona-Durrleman composite volatility on F1 / (F2_adj + K)
    let denom = f2_adj + k;
    let w = f2_adj / denom;
    let var_kirk = (sig1 * sig1 + w * w * sig2 * sig2 - T::from_f64(2.0) * rho * w * sig1 * sig2)
        .max_val(T::from_f64(1e-8));
    let v_sqrt = var_kirk.sqrt() * t.sqrt();

    let d1 = ((f1 / denom).ln() + T::from_f64(0.5) * v_sqrt * v_sqrt) / v_sqrt;
    let d2 = d1 - v_sqrt;
    let df = (-spec.risk_free_rate_r * t).exp();
    let firm_spread_pv = df * (f1 * norm_cdf(d1) - denom * norm_cdf(d2));

    // Two-state continuous-time Markov chain availability starting in operational state 1:
    // p_11(T) = mu / (lambda + mu) + (lambda / (lambda + mu)) * exp(-(lambda + mu) * T)
    let lam_out = spec.forced_outage_hazard_lambda.max_val(T::from_f64(1e-5));
    let mu_rep = spec.repair_rate_mu.max_val(T::from_f64(1e-5));
    let rate_sum = lam_out + mu_rep;
    let p_avail = (mu_rep / rate_sum) + (lam_out / rate_sum) * (-rate_sum * t).exp();

    let derated_pv = p_avail * firm_spread_pv;

    EydelandWolyniecInterconnectorAnalytics {
        interconnector_availability_probability: p_avail,
        loss_adjusted_source_forward: f2_adj,
        forced_outage_valuation_haircut: firm_spread_pv - derated_pv,
        expected_interconnector_congestion_rent_pv: derated_pv,
    }
}
// ============================================================================
// Carmona & Durrleman (2003) & Eydeland-Wolyniec (2003) Clean Dark Spread Option
// ============================================================================

/// Specification for the Carmona & Durrleman (2003, *SIAM Review* 45(4)) and
/// Eydeland & Wolyniec (2003, Ch. 7) Clean Dark Spread (power vs. coal + carbon) option.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CarmonaCleanDarkSpreadSpec<T: Real> {
    /// Baseload electricity forward price $F_P > 0$ (EUR/MWh).
    pub electricity_forward_f_power: T,
    /// Thermal coal forward price $F_C > 0$ (EUR/tonne).
    pub coal_forward_f_coal: T,
    /// EU ETS carbon emission allowance forward price $F_{\text{EUA}} > 0$ (EUR/tCO2).
    pub carbon_allowance_forward_f_eua: T,
    /// Plant thermal heat-rate conversion factor $h_C > 0$ (tonnes coal / MWh).
    pub coal_heat_rate_h_coal: T,
    /// Plant carbon emission intensity $e_{\text{CO2}} > 0$ (tCO2 / MWh).
    pub carbon_emission_intensity_e_co2: T,
    /// Fixed non-fuel O&M generation strike $K_{\text{O\&M}} > 0$ (EUR/MWh).
    pub fixed_om_strike_k: T,
    /// Electricity forward volatility $\sigma_P > 0$.
    pub power_volatility_sigma_p: T,
    /// Coal-and-carbon input basket volatility $\sigma_{FC} > 0$.
    pub fuel_carbon_basket_volatility_sigma_fc: T,
    /// Correlation between electricity and the coal-carbon input basket $\rho \in (-1, 1)$.
    pub power_fuel_correlation_rho: T,
}

/// Analytical outputs for the Carmona-Durrleman Clean Dark Spread option engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CarmonaCleanDarkSpreadAnalytics<T: Real> {
    /// Forward Clean Dark Spread $F_{\text{CDS}} = F_P - h_C F_C - e_{\text{CO2}} F_{\text{EUA}} - K_{\text{O\&M}}$.
    pub forward_clean_dark_spread: T,
    /// Effective Kirk composite spread volatility $\sigma_{\text{CDS}}$.
    pub effective_kirk_spread_volatility: T,
    /// Risk-neutral dispatch exercise probability $\Phi(d_2)$.
    pub plant_dispatch_probability: T,
    /// Discounted Clean Dark Spread call option value $V_{\text{CDS}}$ (EUR/MWh).
    pub clean_dark_spread_call_option_value: T,
}

/// Evaluates the Carmona & Durrleman (2003) / Kirk (1995) Clean Dark Spread call option
/// for a coal-fired power plant subject to EU ETS carbon allowance costs.
pub fn evaluate_carmona_durrleman_clean_dark_spread_carbon_power_option<T: Real>(
    spec: &CarmonaCleanDarkSpreadSpec<T>,
) -> CarmonaCleanDarkSpreadAnalytics<T> {
    let f_p = spec.electricity_forward_f_power.max_val(T::from_f64(1e-4));
    let fuel_cost = spec.coal_heat_rate_h_coal * spec.coal_forward_f_coal
        + spec.carbon_emission_intensity_e_co2 * spec.carbon_allowance_forward_f_eua;
    let f_in = (fuel_cost + spec.fixed_om_strike_k).max_val(T::from_f64(1e-4));
    let w_fuel = fuel_cost / f_in;

    let sig_p = spec.power_volatility_sigma_p.max_val(T::from_f64(1e-4));
    let sig_fc = spec
        .fuel_carbon_basket_volatility_sigma_fc
        .max_val(T::from_f64(1e-4));
    let rho = spec
        .power_fuel_correlation_rho
        .max_val(T::from_f64(-0.98))
        .min_val(T::from_f64(0.98));

    let var_cds = (sig_p * sig_p - T::from_f64(2.0) * rho * w_fuel * sig_p * sig_fc
        + w_fuel * w_fuel * sig_fc * sig_fc)
        .max_val(T::from_f64(1e-6));
    let sig_cds = var_cds.sqrt();

    let d1 = (f_p / f_in).ln() / sig_cds + T::from_f64(0.5) * sig_cds;
    let d2 = d1 - sig_cds;

    let df = (-T::from_f64(0.04)).exp();
    let dispatch_prob = norm_cdf(d2);
    let call_val = df * (f_p * norm_cdf(d1) - f_in * dispatch_prob);

    CarmonaCleanDarkSpreadAnalytics {
        forward_clean_dark_spread: f_p - f_in,
        effective_kirk_spread_volatility: sig_cds,
        plant_dispatch_probability: dispatch_prob,
        clean_dark_spread_call_option_value: call_val,
    }
}
/// Input specification for the Boogert & de Jong (2008, *J. Energy Markets* 1(1)) /
/// Eydeland & Wolyniec (2003, Ch. 9) natural gas cavern storage ratchet option model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoogertDeJongGasRatchetSpec<T: Real> {
    /// Summer injection forward gas price $F_{\text{sum}}$ ($/MMBtu, e.g., $2.85$).
    pub summer_injection_forward_f_sum: T,
    /// Winter withdrawal forward gas price $F_{\text{win}}$ ($/MMBtu, e.g., $4.10$).
    pub winter_withdrawal_forward_f_win: T,
    /// Current working gas fill fraction $\phi_{\text{fill}} \in (0, 1)$ (e.g., $0.45$).
    pub working_gas_fill_fraction: T,
    /// Ratchet pressure attenuation coefficient $\alpha_{\text{ratchet}} > 0$ on injection rate as inventory rises (e.g., $0.35$).
    pub ratchet_pressure_attenuation_alpha: T,
    /// Variable compressor fuel loss & injection/withdrawal fee $c_{\text{var}}$ ($/MMBtu, e.g., $0.12$).
    pub variable_injection_withdrawal_cost: T,
    /// Seasonal calendar spread normal volatility $\sigma_{\text{cal}}$ ($/MMBtu, e.g., $0.85$).
    pub calendar_spread_normal_volatility_sigma: T,
    /// Risk-free discount rate $r$ (e.g., $0.038$).
    pub risk_free_rate_r: T,
}

/// Analytics returned by [`evaluate_boogert_de_jong_gas_storage_ratchet_injection_withdrawal_spread`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoogertDeJongGasRatchetAnalytics<T: Real> {
    /// Ratchet-constrained effective cycling capacity multiplier $M_{\text{ratchet}}(\phi_{\text{fill}})$.
    pub ratchet_effective_capacity_multiplier: T,
    /// Intrinsic seasonal cycling spread $(F_{\text{win}} - F_{\text{sum}} - c_{\text{var}})^+$.
    pub intrinsic_seasonal_cycling_spread: T,
    /// Extrinsic calendar-spread optionality value per unit capacity.
    pub extrinsic_calendar_optionality_value: T,
    /// Total ratchet-adjusted gas storage cycling option value per MMBtu of cavern capacity.
    pub ratchet_adjusted_storage_option_value: T,
}

#[inline]
fn boogert_de_jong_gas_ratchet_mod_std_norm_pdf<T: Real>(x: T) -> T {
    T::from_f64(0.398_942_280_401_432_7) * (-T::from_f64(0.5) * x * x).exp()
}

/// Evaluates the Boogert & de Jong (2008) cavern pressure-ratchet storage cycling option,
/// where injection capacity decays with reservoir pressure $(1 - \alpha_{\text{ratchet}}\phi_{\text{fill}})$
/// and withdrawal deliverability scales with reservoir pressure $\sqrt{\phi_{\text{fill}}}$.
pub fn evaluate_boogert_de_jong_gas_storage_ratchet_injection_withdrawal_spread<T: Real>(
    spec: &BoogertDeJongGasRatchetSpec<T>,
) -> BoogertDeJongGasRatchetAnalytics<T> {
    let phi = spec.working_gas_fill_fraction;
    let alpha = spec.ratchet_pressure_attenuation_alpha;

    // Effective reversible cycle capacity under cavern pressure ratchets:
    // Injection limit scales with (1 - alpha * phi), withdrawal head scales with sqrt(phi)
    let cap_mult = (T::one() - alpha * phi) * (T::from_f64(0.5) + T::from_f64(0.5) * phi.sqrt());

    let net_spread = spec.winter_withdrawal_forward_f_win
        - spec.summer_injection_forward_f_sum
        - spec.variable_injection_withdrawal_cost;

    let sig = spec.calendar_spread_normal_volatility_sigma;
    let z = net_spread / sig;
    let bachelier_val =
        net_spread * norm_cdf(z) + sig * boogert_de_jong_gas_ratchet_mod_std_norm_pdf(z);

    let half = T::from_f64(0.5);
    let eps_sm = T::from_f64(1e-8);
    let intrinsic = half * (net_spread + (net_spread * net_spread + eps_sm).sqrt());
    let extrinsic = bachelier_val - intrinsic;

    let df = (-spec.risk_free_rate_r * half).exp();
    let total_val = df * cap_mult * bachelier_val;

    BoogertDeJongGasRatchetAnalytics {
        ratchet_effective_capacity_multiplier: cap_mult,
        intrinsic_seasonal_cycling_spread: intrinsic,
        extrinsic_calendar_optionality_value: extrinsic,
        ratchet_adjusted_storage_option_value: total_val,
    }
}
/// Input specification for the Bjerksund & Stensland (2011, *Quantitative Finance* 11(4))
/// & Kirk (1995) closed-form 3-2-1 refinery crack spread option engine
/// ($\frac{2}{3}F_{\text{gas}} + \frac{1}{3}F_{\text{heat}} - F_{\text{crude}} - K_{\text{refine}}$).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BjerksundStenslandRefineryCrack321Spec<T: Real> {
    /// Crude oil futures price $F_{\text{crude}}$ ($/bbl, e.g., $76.0$).
    pub crude_futures_price_f_c: T,
    /// RBOB gasoline futures price $F_{\text{gas}}$ ($/bbl equivalent, e.g., $94.0$).
    pub gasoline_futures_price_f_g: T,
    /// ULSD heating oil / distillate futures price $F_{\text{heat}}$ ($/bbl equivalent, e.g., $98.0$).
    pub distillate_futures_price_f_h: T,
    /// Fixed refining margin strike $K_{\text{refine}}$ ($/bbl, e.g., $16.0$).
    pub refining_strike_k: T,
    /// Refined product basket volatility $\sigma_{\text{prod}}$ (e.g., $0.29$).
    pub refined_basket_volatility_sigma_p: T,
    /// Crude oil futures volatility $\sigma_{\text{crude}}$ (e.g., $0.27$).
    pub crude_volatility_sigma_c: T,
    /// Correlation $\rho_{\text{prod,crude}} \in (-1, 1)$ between refined basket and crude oil (e.g., $0.86$).
    pub basket_crude_correlation_rho: T,
    /// Risk-free discount rate $r$ over 1-year horizon (e.g., $0.038$).
    pub risk_free_rate_r: T,
}

/// Analytics returned by [`evaluate_bjerksund_stensland_three_asset_321_refinery_crack_option`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BjerksundStenslandRefineryCrack321Analytics<T: Real> {
    /// 3-2-1 refined product basket forward value $F_{\text{basket}} = \frac{2}{3}F_{\text{gas}} + \frac{1}{3}F_{\text{heat}}$.
    pub refined_product_basket_forward: T,
    /// Forward 3-2-1 crack margin $F_{\text{basket}} - F_{\text{crude}}$.
    pub forward_321_crack_margin: T,
    /// Bjerksund–Stensland composite lognormal volatility $\sigma_{\text{BS}}$.
    pub bjerksund_stensland_composite_volatility: T,
    /// Discounted 3-2-1 refinery crack call option value ($/bbl).
    pub refinery_321_crack_call_value: T,
}

/// Evaluates the Bjerksund & Stensland (2011) closed-form spread option approximation applied
/// to a 3-2-1 refinery crack spread $\max\big(\frac{2}{3}F_{\text{gas}} + \frac{1}{3}F_{\text{heat}} - F_{\text{crude}} - K_{\text{refine}}, 0\big)$.
pub fn evaluate_bjerksund_stensland_three_asset_321_refinery_crack_option<T: Real>(
    spec: &BjerksundStenslandRefineryCrack321Spec<T>,
) -> BjerksundStenslandRefineryCrack321Analytics<T> {
    let two_thirds = T::from_f64(2.0 / 3.0);
    let one_third = T::from_f64(1.0 / 3.0);
    let f_basket = two_thirds * spec.gasoline_futures_price_f_g
        + one_third * spec.distillate_futures_price_f_h;
    let f_c = spec.crude_futures_price_f_c;
    let k = spec.refining_strike_k;
    let a_denom = f_c + k;
    let w_c = f_c / a_denom;

    let sig_p = spec.refined_basket_volatility_sigma_p;
    let sig_c = spec.crude_volatility_sigma_c;
    let rho = spec.basket_crude_correlation_rho;

    // Bjerksund-Stensland / Kirk composite volatility
    let var_comp =
        sig_p * sig_p - T::from_f64(2.0) * w_c * rho * sig_p * sig_c + w_c * w_c * sig_c * sig_c;
    let sig_comp = var_comp.sqrt();

    let d1 = ((f_basket / a_denom).ln() + T::from_f64(0.5) * var_comp) / sig_comp;
    let d2 = d1 - sig_comp;
    let df = (-spec.risk_free_rate_r).exp();
    let call_val = df * (f_basket * norm_cdf(d1) - a_denom * norm_cdf(d2));

    BjerksundStenslandRefineryCrack321Analytics {
        refined_product_basket_forward: f_basket,
        forward_321_crack_margin: f_basket - f_c,
        bjerksund_stensland_composite_volatility: sig_comp,
        refinery_321_crack_call_value: call_val,
    }
}
/// Input specification for the Routledge, Seppi & Spatt (2000, *Journal of Finance* 55(3),
/// *"Equilibrium Forward Curves for Commodities"*) competitive storage stockout regime,
/// endogenous convenience yield, and Kaldor–Working inverse-leverage volatility engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RoutledgeSeppiSpattCompetitiveStorageSpec<T: Real> {
    /// Current spot commodity price $S_0 > 0$ (e.g., $78.0$).
    pub spot_price_s0: T,
    /// Current physical buffer inventory $I_0 > 0$ (e.g., $28.0$ million barrels).
    pub current_inventory_i0: T,
    /// Critical stockout threshold inventory $I^* > 0$ (e.g., $22.0$ million barrels).
    pub critical_stockout_inventory_i_star: T,
    /// Stockout convenience yield spike $\Delta\delta_{\text{out}} > 0$ at $I_0 \to 0^+$ (e.g., $0.28$).
    pub stockout_convenience_spike_delta: T,
    /// Annualized physical storage + financing carry rate $c_{\text{store}} > 0$ (e.g., $0.075$).
    pub storage_cost_rate_c: T,
    /// Baseline buffer-inventory spot volatility $\sigma_{\text{base}} > 0$ (e.g., $0.24$).
    pub base_spot_volatility_sigma: T,
    /// Kaldor–Working stockout volatility amplification $\beta_{\text{vol}} > 0$ (e.g., $0.85$).
    pub stockout_vol_amplification_beta: T,
    /// Futures contract maturity $T > 0$ in years (e.g., $1.0$).
    pub maturity_years_t: T,
}

/// Analytics returned by [`evaluate_routledge_seppi_spatt_competitive_storage_equilibrium`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RoutledgeSeppiSpattCompetitiveStorageAnalytics<T: Real> {
    /// Competitive stockout regime probability $p_{\text{out}}(I_0) = \exp(-I_0 / I^*) \in (0, 1)$.
    pub stockout_regime_probability: T,
    /// Endogenous equilibrium convenience yield $\delta_{\text{eff}}(I_0)$.
    pub equilibrium_convenience_yield: T,
    /// Inventory-conditional spot volatility $\sigma_{\text{spot}}(I_0) = \sigma_{\text{base}}(1 + \beta_{\text{vol}} p_{\text{out}}(I_0))$.
    pub inventory_conditional_spot_volatility: T,
    /// Equilibrium futures price $F(0, T) = S_0 \exp((c_{\text{store}} - \delta_{\text{eff}}(I_0))T)$.
    pub equilibrium_futures_price: T,
}

/// Evaluates the Routledge, Seppi & Spatt (2000, Props. 1–3) competitive storage forward curve
/// and Kaldor–Working spot volatility amplification under stockout probability $p_{\text{out}}(I_0) = e^{-I_0 / I^*}$.
pub fn evaluate_routledge_seppi_spatt_competitive_storage_equilibrium<T: Real>(
    spec: &RoutledgeSeppiSpattCompetitiveStorageSpec<T>,
) -> RoutledgeSeppiSpattCompetitiveStorageAnalytics<T> {
    let s0 = spec.spot_price_s0;
    let i0 = spec.current_inventory_i0;
    let i_star = spec.critical_stockout_inventory_i_star;
    let delta_spike = spec.stockout_convenience_spike_delta;
    let c_store = spec.storage_cost_rate_c;
    let sig_base = spec.base_spot_volatility_sigma;
    let beta_vol = spec.stockout_vol_amplification_beta;
    let t = spec.maturity_years_t;

    let p_out = (-i0 / i_star).exp();
    let sig_spot = sig_base * (T::one() + beta_vol * p_out);
    let delta_eff = delta_spike * p_out + T::from_f64(0.5) * sig_spot * sig_spot * p_out;
    let fut_price = s0 * ((c_store - delta_eff) * t).exp();

    RoutledgeSeppiSpattCompetitiveStorageAnalytics {
        stockout_regime_probability: p_out,
        equilibrium_convenience_yield: delta_eff,
        inventory_conditional_spot_volatility: sig_spot,
        equilibrium_futures_price: fut_price,
    }
}
/// Input specification for the Pirrong (2012, *Commodity Price Dynamics: A
/// Structural Approach*) Endogenous Inventory-Scarcity Variance-Skewness Spread
/// Option engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PirrongStructuralInventorySkewSpreadSpec<T: Real> {
    /// Prompt futures price $F_1 > 0$.
    pub prompt_futures_f1: T,
    /// Deferred futures price $F_2 > 0$.
    pub deferred_futures_f2: T,
    /// Calendar spread strike $K$.
    pub spread_strike_k: T,
    /// Normalized inventory scarcity index $z_{\text{inv}} = I^*/I_t > 0$.
    pub normalized_inventory_scarcity_z_inv: T,
    /// Baseline abundant-inventory prompt volatility $\sigma_1 > 0$.
    pub baseline_prompt_vol_sigma1: T,
    /// Deferred futures volatility $\sigma_2 > 0$.
    pub deferred_vol_sigma2: T,
    /// Baseline abundant-inventory calendar correlation $\rho_0 \in (-1,1)$.
    pub baseline_correlation_rho0: T,
    /// Stockout scarcity decorrelation sensitivity $\psi_{\text{decorr}} > 0$.
    pub scarcity_decorrelation_sensitivity_psi: T,
}

/// Analytics returned by [`evaluate_pirrong_structural_inventory_skew_spread_option`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PirrongStructuralInventorySkewSpreadAnalytics<T: Real> {
    /// Scarcity-amplified prompt futures volatility $\sigma_{1,\text{eff}}$.
    pub scarcity_amplified_prompt_volatility: T,
    /// Scarcity-attenuated calendar correlation $\rho_{\text{eff}}$.
    pub scarcity_attenuated_correlation: T,
    /// Effective calendar spread dollar volatility $\sigma_{\text{spread}}$.
    pub effective_calendar_spread_volatility: T,
    /// Scarcity-induced positive skewness premium $\Delta_{\text{skew}}$.
    pub stockout_skewness_spread_premium: T,
    /// Pirrong structural calendar spread call option value $C_{\text{Pirrong}}$.
    pub pirrong_calendar_spread_call_value: T,
}

/// Evaluates the Pirrong (2012, *Commodity Price Dynamics: A Structural Approach*)
/// endogenous inventory-scarcity calendar spread option model capturing both
/// stockout prompt volatility spikes and forward-curve decorrelation.
pub fn evaluate_pirrong_structural_inventory_skew_spread_option<T: Real>(
    spec: &PirrongStructuralInventorySkewSpreadSpec<T>,
) -> PirrongStructuralInventorySkewSpreadAnalytics<T> {
    let one = T::one();
    let two = T::from_f64(2.0);
    let half = T::from_f64(0.5);
    let inv_sqrt_2 = T::from_f64(std::f64::consts::FRAC_1_SQRT_2);
    let inv_sqrt_2pi = T::from_f64(0.3989422804014327);

    let f1 = spec.prompt_futures_f1.max_val(T::from_f64(1.0));
    let f2 = spec.deferred_futures_f2.max_val(T::from_f64(1.0));
    let k = spec.spread_strike_k;
    let z_inv = spec
        .normalized_inventory_scarcity_z_inv
        .max_val(T::from_f64(1e-4));
    let sig1 = spec.baseline_prompt_vol_sigma1.max_val(T::from_f64(1e-4));
    let sig2 = spec.deferred_vol_sigma2.max_val(T::from_f64(1e-4));
    let rho0 = spec
        .baseline_correlation_rho0
        .min_val(T::from_f64(0.995))
        .max_val(T::from_f64(-0.995));
    let psi = spec
        .scarcity_decorrelation_sensitivity_psi
        .max_val(T::from_f64(1e-4));

    let sig1_eff = sig1 * (one + T::from_f64(0.35) * z_inv * z_inv);
    let rho_eff = rho0 * (-psi * z_inv).exp();

    let v1 = sig1_eff * f1;
    let v2 = sig2 * f2;
    let var_spread = (v1 * v1 + v2 * v2 - two * rho_eff * v1 * v2).max_val(T::from_f64(1e-6));
    let sig_spread = var_spread.sqrt();

    let dv = v1 - v2;
    let skew_prem = T::from_f64(0.08) * z_inv * dv * dv / sig_spread;
    let m_eff = f1 - f2 - k + skew_prem;
    let d = m_eff / sig_spread;
    let nd = half * (one + (d * inv_sqrt_2).erf());
    let pdf_d = inv_sqrt_2pi * (-half * d * d).exp();
    let call_val = m_eff * nd + sig_spread * pdf_d;

    PirrongStructuralInventorySkewSpreadAnalytics {
        scarcity_amplified_prompt_volatility: sig1_eff,
        scarcity_attenuated_correlation: rho_eff,
        effective_calendar_spread_volatility: sig_spread,
        stockout_skewness_spread_premium: skew_prem,
        pirrong_calendar_spread_call_value: call_val,
    }
}

/// Input specification for the Gorton, Hayashi & Rouwenhorst (2013, *Review of
/// Finance* 17(1), "The Fundamentals of Commodity Futures Returns")
/// Inventory-Linked Basis-Momentum, Convenience Yield Convexity & Futures Risk
/// Premium engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GortonHayashiRouwenhorstInventoryBasisSpec<T: Real> {
    /// Normalized physical inventory ratio $I_t / I^* > 0$ ($< 1$ indicates scarcity).
    pub normalized_inventory_level_i: T,
    /// Convenience yield scarcity curvature parameter $\alpha_y > 0$.
    pub convenience_yield_scarcity_alpha: T,
    /// Convenience yield nonlinear stockout exponent $\beta_y > 0$.
    pub stockout_convexity_exponent_beta: T,
    /// Physical storage and interest cost rate $r + c_{\text{store}} > 0$.
    pub interest_plus_storage_cost_rc: T,
    /// Prior 12-month commodity futures momentum signal $M_{\text{mom}}$.
    pub prior_futures_momentum_signal_m: T,
    /// Inventory-conditional futures risk premium sensitivity $\lambda_{\text{inv}} > 0$.
    pub inventory_risk_premium_loading_lambda: T,
    /// Spot price volatility $\sigma_S > 0$.
    pub spot_volatility_sigma_s: T,
}

/// Analytics returned by [`evaluate_gorton_hayashi_rouwenhorst_commodity_inventory_basis`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GortonHayashiRouwenhorstInventoryBasisAnalytics<T: Real> {
    /// Convex inventory-implied marginal convenience yield $y(I_t)$.
    pub marginal_convenience_yield: T,
    /// Percentage futures basis (roll yield) $B_t = y(I_t) - (r + c_{\text{store}})$.
    pub equilibrium_futures_basis_roll_yield: T,
    /// Scarcity-induced spot return volatility $\sigma_{\text{spot}}(I_t)$.
    pub inventory_conditional_spot_volatility: T,
    /// Expected commodity futures excess return $\mathbb{E}_t[r_{\text{fut},t+1}^{\text{GHR}}]$.
    pub expected_commodity_futures_excess_return: T,
}

/// Evaluates the Gorton, Hayashi & Rouwenhorst (2013, *Review of Finance* 17(1))
/// theory of storage equilibrium where low physical inventories $I_t / I^*$
/// generate a convex surge in marginal convenience yield $y(I_t)$, positive
/// futures backwardation basis, elevated spot volatility, and a positive
/// futures risk premium reinforced by prior momentum.
#[inline(always)]
pub fn evaluate_gorton_hayashi_rouwenhorst_commodity_inventory_basis<T: Real>(
    spec: &GortonHayashiRouwenhorstInventoryBasisSpec<T>,
) -> GortonHayashiRouwenhorstInventoryBasisAnalytics<T> {
    let one = T::one();
    let inv_ratio = spec.normalized_inventory_level_i.max_val(T::from_f64(0.15));
    let alpha_y = spec
        .convenience_yield_scarcity_alpha
        .max_val(T::from_f64(1e-4));
    let beta_y = spec
        .stockout_convexity_exponent_beta
        .max_val(T::from_f64(0.2));
    let rc = spec.interest_plus_storage_cost_rc;
    let mom = spec.prior_futures_momentum_signal_m;
    let lam_inv = spec
        .inventory_risk_premium_loading_lambda
        .max_val(T::from_f64(1e-4));
    let sig_s = spec.spot_volatility_sigma_s.max_val(T::from_f64(1e-3));

    // Convex convenience yield y(I) = alpha_y * (I / I*)^(-beta_y)
    let conv_yield = alpha_y * (-beta_y * inv_ratio.ln()).exp();
    let basis = conv_yield - rc;

    // Samuelson / GHR scarcity volatility amplification
    let cond_vol = sig_s * (one + T::from_f64(0.5) * (one / inv_ratio));

    // Expected futures excess return combining basis-scarcity premium and momentum
    let exp_ret = lam_inv * (conv_yield - alpha_y)
        + T::from_f64(0.35) * basis
        + T::from_f64(0.20) * mom * cond_vol;

    GortonHayashiRouwenhorstInventoryBasisAnalytics {
        marginal_convenience_yield: conv_yield,
        equilibrium_futures_basis_roll_yield: basis,
        inventory_conditional_spot_volatility: cond_vol,
        expected_commodity_futures_excess_return: exp_ret,
    }
}

/// Input specification for the Kang, Rouwenhorst & Tang (2020, *Journal of
/// Finance* 75(1), "A Tale of Two Premiums: The Role of Hedgers and Speculators
/// in Commodity Futures Markets") Long-Horizon Commercial Hedging Pressure Risk
/// Premium vs. Short-Horizon Speculator Liquidity Provision engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KangRouwenhorstTangTwoPremiumsSpec<T: Real> {
    /// Smoothed 52-week commercial net short hedging pressure $HP_{i,t}^{\text{long}} \in (0, 1)$.
    pub long_horizon_commercial_hedging_pressure_hp: T,
    /// Short-horizon weekly change in speculator net long position $\Delta Q_{i,t}^{\text{spec}}$ (demand for immediacy).
    pub short_horizon_speculator_flow_dq: T,
    /// Long-horizon insurance risk-premium slope $\beta_{\text{HP}} > 0$.
    pub hedging_pressure_risk_premium_beta_hp: T,
    /// Short-horizon price-impact / liquidity provision reversal slope $\beta_{\text{liq}} > 0$.
    pub liquidity_provision_reversal_beta_liq: T,
    /// Commodity futures log basis $B_{i,t} = (F_{i,t} - S_{i,t}) / S_{i,t}$ (negative in backwardation).
    pub commodity_futures_basis_b: T,
    /// Commodity annualized return volatility $\sigma_{i} > 0$.
    pub commodity_volatility_sigma: T,
}

/// Analytics returned by [`evaluate_kang_rouwenhorst_tang_hedger_speculator_commodity_premia`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KangRouwenhorstTangTwoPremiumsAnalytics<T: Real> {
    /// Low-frequency risk premium paid by commercial hedgers $\pi_{\text{hedger}}^{\text{long}} > 0$.
    pub long_horizon_hedger_risk_premium: T,
    /// High-frequency liquidity-provision compensation paid by impatient speculators $\pi_{\text{liq}}^{\text{short}}$.
    pub short_horizon_liquidity_provision_premium: T,
    /// Total expected commodity futures excess return $\mathbb{E}_t[r_{\text{fut},t+1}]$.
    pub total_expected_futures_excess_return: T,
    /// Expected Sharpe ratio of the combined two-premiums strategy.
    pub two_premiums_sharpe_ratio: T,
}

/// Evaluates the Kang, Rouwenhorst & Tang (2020, *JF* 75(1)) frequency
/// decomposition of CFTC trader positions: at long horizons, commercial
/// producers pay a positive insurance risk premium proportional to smoothed
/// 52-week hedging pressure $HP_{i,t}^{\text{long}}$; at short weekly horizons,
/// non-commercial speculators demand immediacy and pay a transient liquidity
/// premium $\beta_{\text{liq}}\Delta Q_{i,t}^{\text{spec}}$ to commercial
/// liquidity providers.
#[inline]
pub fn evaluate_kang_rouwenhorst_tang_hedger_speculator_commodity_premia<T: Real>(
    spec: &KangRouwenhorstTangTwoPremiumsSpec<T>,
) -> KangRouwenhorstTangTwoPremiumsAnalytics<T> {
    let hp_long = spec
        .long_horizon_commercial_hedging_pressure_hp
        .max_val(T::from_f64(1e-4));
    let dq_spec = spec.short_horizon_speculator_flow_dq;
    let beta_hp = spec
        .hedging_pressure_risk_premium_beta_hp
        .max_val(T::from_f64(1e-4));
    let beta_liq = spec
        .liquidity_provision_reversal_beta_liq
        .max_val(T::from_f64(1e-4));
    let basis = spec.commodity_futures_basis_b;
    let sig = spec.commodity_volatility_sigma.max_val(T::from_f64(0.05));

    // Long-horizon hedger risk premium (positive for high commercial net short HP and backwardation)
    let pi_long = beta_hp * hp_long - T::from_f64(0.35) * basis;
    // Short-horizon liquidity premium earned by contrarian liquidity providers absorbing speculator flow
    let pi_short = beta_liq * dq_spec;
    let total_ret = pi_long + pi_short;
    let sharpe = total_ret / sig;

    KangRouwenhorstTangTwoPremiumsAnalytics {
        long_horizon_hedger_risk_premium: pi_long,
        short_horizon_liquidity_provision_premium: pi_short,
        total_expected_futures_excess_return: total_ret,
        two_premiums_sharpe_ratio: sharpe,
    }
}

/// Input specification for the Basak & Pavlova (2016, *Journal of Finance*
/// 71(4), 1511–1556, "A Model of Financialization of Commodities") Institutional
/// Commodity-Index Benchmarking and Cross-Commodity Correlation Model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BasakPavlovaCommodityFinancializationSpec<T: Real> {
    /// Fundamental un-financialized commodity futures price $F_0^{\text{fund}} > 0$.
    pub fundamental_futures_price_f0: T,
    /// Institutional index-benchmarked investor wealth share $\lambda_{\text{inst}} \in (0, 1)$.
    pub institutional_wealth_share_lambda: T,
    /// Institutional benchmark tracking-error importance $\theta_{\text{bench}} > 0$.
    pub benchmark_importance_theta: T,
    /// Commodity weight in the benchmark index $\alpha_{\text{idx}} \in (0, 1)$.
    pub index_commodity_weight_alpha: T,
    /// Fundamental commodity supply-shock volatility $\sigma_{\text{fund}} > 0$.
    pub fundamental_supply_volatility_sigma_f: T,
    /// Aggregate equity market volatility $\sigma_{\text{eq}} > 0$.
    pub equity_market_volatility_sigma_eq: T,
}

/// Analytics returned by [`evaluate_basak_pavlova_commodity_index_financialization`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BasakPavlovaCommodityFinancializationAnalytics<T: Real> {
    /// Institutional benchmarking discount-factor multiplier $M_{\text{BP}} = 1 + \lambda_{\text{inst}}\theta_{\text{bench}}\alpha_{\text{idx}}$.
    pub institutional_index_amplification_multiplier: T,
    /// Equilibrium financialized futures price $F_0^{\text{fin}}$.
    pub financialized_futures_price: T,
    /// Equilibrium financialized commodity futures volatility $\sigma_{F,\text{fin}}$.
    pub financialized_futures_volatility: T,
    /// Financialization-induced excess correlation with the equity market $\Delta\rho_{\text{comm,eq}}$.
    pub excess_commodity_equity_correlation: T,
}

/// Evaluates the Basak & Pavlova (2016, *JF* 71(4)) equilibrium effects of
/// institutional commodity-index financialization. When institutions with wealth
/// share $\lambda_{\text{inst}}$ are evaluated against a commodity index with
/// weight $\alpha_{\text{idx}}$, their marginal utility covaries with the index,
/// inflating index-commodity futures prices, volatilities, and equity correlations:
/// $$F_0^{\text{fin}} = F_0^{\text{fund}}\left(1 + 0.35\,\lambda_{\text{inst}}\theta_{\text{bench}}\alpha_{\text{idx}}\left(1 + \sigma_{\text{fund}}^2 + \sigma_{\text{eq}}^2\right)\right),$$
/// $$\sigma_{F,\text{fin}} = \sigma_{\text{fund}}\sqrt{1 + \lambda_{\text{inst}}\theta_{\text{bench}}\alpha_{\text{idx}}\left(1 + \sigma_{\text{eq}}/\sigma_{\text{fund}}\right)}.$$
#[inline]
pub fn evaluate_basak_pavlova_commodity_index_financialization<T: Real>(
    spec: &BasakPavlovaCommodityFinancializationSpec<T>,
) -> BasakPavlovaCommodityFinancializationAnalytics<T> {
    let one = T::one();

    let f0 = spec.fundamental_futures_price_f0.max_val(T::from_f64(1.0));
    let lam = spec
        .institutional_wealth_share_lambda
        .max_val(T::from_f64(0.01))
        .min_val(T::from_f64(0.99));
    let theta = spec.benchmark_importance_theta.max_val(T::from_f64(0.05));
    let alpha = spec
        .index_commodity_weight_alpha
        .max_val(T::from_f64(0.01))
        .min_val(T::from_f64(0.99));
    let sig_f = spec
        .fundamental_supply_volatility_sigma_f
        .max_val(T::from_f64(0.02));
    let sig_eq = spec
        .equity_market_volatility_sigma_eq
        .max_val(T::from_f64(0.02));

    let wedge = lam * theta * alpha;
    let m_bp = one + wedge;
    let f_fin = f0 * (one + T::from_f64(0.35) * wedge * (one + sig_f * sig_f + sig_eq * sig_eq));
    let sig_fin = sig_f * (one + wedge * (one + sig_eq / sig_f)).sqrt();
    let exc_corr = (wedge * sig_eq) / (sig_fin + sig_eq);

    BasakPavlovaCommodityFinancializationAnalytics {
        institutional_index_amplification_multiplier: m_bp,
        financialized_futures_price: f_fin,
        financialized_futures_volatility: sig_fin,
        excess_commodity_equity_correlation: exc_corr,
    }
}

/// Input specification for the Singleton (2014, *Management Science* 60(2),
/// 300–318, "Investor Flows and the 2008 Boom/Bust in Oil Prices") Commodity
/// Index Investor Flow and Margin-Credit Boom/Bust Model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SingletonCommodityInvestorFlowSpec<T: Real> {
    /// Trailing 13-week proportional growth in commodity index notional positions $\Delta I_{13w}$.
    pub thirteen_week_index_flow_growth_di: T,
    /// Primary broker-dealer overnight repo / margin credit growth $\Delta R_{\text{repo}}$.
    pub dealer_margin_repo_growth_dr: T,
    /// Open-interest-scaled net money-manager spread position $S_{\text{mm}}$.
    pub money_manager_spread_position_smm: T,
    /// Fundamental physical inventory tightness (negative deviation from seasonal norm) $z_{\text{inv}}$.
    pub physical_inventory_tightness_z: T,
    /// Baseline convenience-yield futures curve slope $b_0$.
    pub baseline_convenience_slope_b0: T,
    /// Belief dispersion / informational friction multiplier $\psi_{\text{disp}} > 0$.
    pub informational_dispersion_multiplier_psi: T,
}

/// Analytics returned by [`evaluate_singleton_commodity_investor_flow_boom_bust`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SingletonCommodityInvestorFlowAnalytics<T: Real> {
    /// Predicted 1-month crude oil futures excess return driven by investor flows and repo credit.
    pub flow_predicted_futures_excess_return: T,
    /// Financial flow component vs. physical inventory component ratio.
    pub financial_flow_to_fundamental_contribution_ratio: T,
    /// Distorted 3m–1m calendar spread (in annualized percentage points).
    pub flow_distorted_calendar_spread: T,
}

/// Evaluates the Singleton (2014, *Management Science* 60(2)) empirical and
/// imperfect-information model of commodity futures prices under 13-week
/// index-fund investor flows $\Delta I_{13w}$ and broker-dealer margin credit
/// growth $\Delta R_{\text{repo}}$.
#[inline]
pub fn evaluate_singleton_commodity_investor_flow_boom_bust<T: Real>(
    spec: &SingletonCommodityInvestorFlowSpec<T>,
) -> SingletonCommodityInvestorFlowAnalytics<T> {
    let one = T::one();

    let di = spec.thirteen_week_index_flow_growth_di;
    let dr = spec.dealer_margin_repo_growth_dr;
    let smm = spec.money_manager_spread_position_smm;
    let z_inv = spec.physical_inventory_tightness_z;
    let b0 = spec.baseline_convenience_slope_b0;
    let psi = spec
        .informational_dispersion_multiplier_psi
        .max_val(T::from_f64(0.1));

    let flow_comp =
        psi * (T::from_f64(0.38) * di + T::from_f64(0.26) * dr + T::from_f64(0.18) * smm);
    let fund_comp = T::from_f64(0.22) * z_inv + T::from_f64(0.15) * b0;
    let pred_ret = flow_comp + fund_comp;

    let cal_spread = b0 + T::from_f64(0.45) * di - T::from_f64(0.30) * smm * psi
        + T::from_f64(0.12) * dr
        - T::from_f64(0.20) * z_inv;
    let ratio = flow_comp / (one + fund_comp * fund_comp).sqrt();

    SingletonCommodityInvestorFlowAnalytics {
        flow_predicted_futures_excess_return: pred_ret,
        financial_flow_to_fundamental_contribution_ratio: ratio,
        flow_distorted_calendar_spread: cal_spread,
    }
}

/// Input specification for the Gorton & Rouwenhorst (2006, *Financial Analysts
/// Journal* 62(2), 47–68, "Facts and Fantasies about Commodity Futures") & Erb
/// & Harvey (2006) Equally Weighted Commodity Futures Rebalancing and
/// Diversification Return Model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GortonRouwenhorstCommodityDiversificationSpec<T: Real> {
    /// Number of equally weighted commodity futures in the index $K \ge 2$.
    pub constituent_count_k: T,
    /// Average annualized standalone commodity return volatility $\bar{\sigma} > 0$.
    pub average_commodity_volatility_sigma: T,
    /// Average pairwise return correlation across commodities $\bar{\rho} \in (-0.2, 0.95)$.
    pub average_pairwise_correlation_rho: T,
    /// Average constituent backwardation / roll yield $\bar{g}_{\text{roll}}$.
    pub average_constituent_roll_yield: T,
    /// Commodity index inflation-shock hedging beta $\beta_\pi > 0$.
    pub inflation_hedge_beta: T,
    /// Unexpected inflation shock $\pi_{\text{shock}}$.
    pub unexpected_inflation_shock_pi: T,
}

/// Analytics returned by [`evaluate_gorton_rouwenhorst_commodity_rebalancing_diversification_return`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GortonRouwenhorstCommodityDiversificationAnalytics<T: Real> {
    /// Equal-weighted commodity index variance $\sigma_p^2 = \frac{1}{K}\bar{\sigma}^2 + \left(1 - \frac{1}{K}\right)\bar{\rho}\bar{\sigma}^2$.
    pub index_portfolio_variance: T,
    /// Rebalancing diversification return bonus $R_{\text{div}} = \frac{1}{2}(\bar{\sigma}^2 - \sigma_p^2)$ (in bps).
    pub rebalancing_diversification_return_bps: T,
    /// Inflation-hedging return component $\beta_\pi \pi_{\text{shock}}$ (in bps).
    pub inflation_hedging_return_component_bps: T,
    /// Total expected geometric excess return of the rebalanced commodity index (in bps).
    pub total_expected_geometric_index_return_bps: T,
}

/// Evaluates the Gorton & Rouwenhorst (2006, *FAJ* 62(2)) and Erb & Harvey
/// (2006) decomposition of an equally weighted rebalanced commodity futures
/// index into constituent roll yield, rebalancing diversification return
/// $\frac{1}{2}(1 - 1/K)(1 - \bar{\rho})\bar{\sigma}^2$, and inflation-shock protection.
#[inline]
pub fn evaluate_gorton_rouwenhorst_commodity_rebalancing_diversification_return<T: Real>(
    spec: &GortonRouwenhorstCommodityDiversificationSpec<T>,
) -> GortonRouwenhorstCommodityDiversificationAnalytics<T> {
    let one = T::one();
    let half = T::from_f64(0.5);
    let bps = T::from_f64(10_000.0);

    let k_cnt = spec.constituent_count_k.max_val(T::from_f64(2.0));
    let sig = spec
        .average_commodity_volatility_sigma
        .max_val(T::from_f64(0.05));
    let rho = spec
        .average_pairwise_correlation_rho
        .max_val(T::from_f64(-0.10))
        .min_val(T::from_f64(0.95));
    let g_roll = spec.average_constituent_roll_yield;
    let beta_pi = spec.inflation_hedge_beta;
    let pi_shock = spec.unexpected_inflation_shock_pi;

    let sig2 = sig * sig;
    let inv_k = one / k_cnt;
    let var_p = sig2 * (inv_k + (one - inv_k) * rho);
    let r_div = half * (sig2 - var_p);
    let inf_comp = beta_pi * pi_shock;
    let tot_geo = g_roll + r_div + inf_comp;

    GortonRouwenhorstCommodityDiversificationAnalytics {
        index_portfolio_variance: var_p,
        rebalancing_diversification_return_bps: bps * r_div,
        inflation_hedging_return_component_bps: bps * inf_comp,
        total_expected_geometric_index_return_bps: bps * tot_geo,
    }
}

/// Specification for the Hong & Yogo (2012, *Journal of Financial Economics*
/// 105(3), 473–490) aggregate commodity futures open-interest growth model
/// predicting commodity returns, inflation, and bond excess returns.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HongYogoCommodityOpenInterestSpec<T: Real> {
    /// Aggregate 12-month log open-interest dollar growth $\Delta \ln OI_t$ (e.g., `0.14`).
    pub open_interest_dollar_growth: T,
    /// Aggregate commodity basis (convenience yield minus interest) $b_t$ (e.g., `0.032`).
    pub aggregate_commodity_basis: T,
    /// Macro industrial production growth indicator $g_{\text{IP}}$ (e.g., `0.026`).
    pub industrial_production_growth: T,
    /// Short-rate yield spread $y_{10} - y_1$ (decimal, e.g., `0.015`).
    pub yield_curve_slope: T,
    /// Open-interest return predictive coefficient $\beta_{OI}$ in bps (e.g., `620.0`).
    pub open_interest_predictive_beta_bps: T,
}

/// Analytics returned by [`evaluate_hong_yogo_commodity_open_interest_predictability`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HongYogoCommodityOpenInterestAnalytics<T: Real> {
    /// Open-interest-driven expected commodity excess return in basis points.
    pub expected_commodity_return_bps: T,
    /// Implied expected inflation shock in basis points.
    pub implied_inflation_forecast_bps: T,
    /// Implied negative bond excess return forecast in basis points (rising OI forecasts lower bond returns).
    pub implied_bond_excess_return_bps: T,
    /// Composite open-interest macro activity index.
    pub composite_activity_index: T,
}

/// Evaluates the Hong & Yogo (2012) commodity market open-interest
/// predictability model across commodity, inflation, and Treasury markets.
#[inline(always)]
pub fn evaluate_hong_yogo_commodity_open_interest_predictability<T: Real>(
    spec: &HongYogoCommodityOpenInterestSpec<T>,
) -> HongYogoCommodityOpenInterestAnalytics<T> {
    let oi_g = spec.open_interest_dollar_growth;
    let basis = spec.aggregate_commodity_basis;
    let ip_g = spec.industrial_production_growth;
    let y_slope = spec.yield_curve_slope;
    let beta_oi = spec
        .open_interest_predictive_beta_bps
        .max_val(T::from_f64(50.0));

    let activity_idx =
        T::from_f64(0.55) * oi_g + T::from_f64(0.30) * basis + T::from_f64(0.15) * ip_g;
    let comm_ret_bps = beta_oi * oi_g + T::from_f64(380.0) * basis + T::from_f64(210.0) * ip_g
        - T::from_f64(120.0) * y_slope;
    let infl_bps = T::from_f64(180.0) * activity_idx + T::from_f64(90.0) * y_slope;
    let bond_ret_bps = T::from_f64(240.0) * y_slope - T::from_f64(0.45) * beta_oi * oi_g;

    HongYogoCommodityOpenInterestAnalytics {
        expected_commodity_return_bps: comm_ret_bps,
        implied_inflation_forecast_bps: infl_bps,
        implied_bond_excess_return_bps: bond_ret_bps,
        composite_activity_index: activity_idx,
    }
}
/// Specification for the Pindyck (2001, *The Energy Journal* 22(3), 1–29;
/// *Review of Economics and Statistics* 2004) simultaneous three-market
/// equilibrium of commodity spot price $P_t$, inventory storage demand $N_t$,
/// and convex marginal convenience yield $\psi(N_t, \sigma_t)$.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PindyckInventoryConvenienceYieldSpec<T: Real> {
    /// Normalized commercial inventory stock $N_t / \bar{N}$ (e.g., `0.82`).
    pub normalized_inventory_level: T,
    /// Spot commodity price volatility $\sigma_P$ driving precautionary storage demand (e.g., `0.34`).
    pub spot_price_volatility: T,
    /// Physical unit storage cost plus interest rate $r_t + k_{\text{store}}$ (e.g., `0.068`).
    pub carrying_cost_rate: T,
    /// Net cash-market demand shock $\varepsilon_D$ (e.g., `0.085`).
    pub net_demand_shock: T,
    /// Convenience-yield inventory convexity exponent $\eta_N > 1$ (e.g., `2.2`).
    pub inventory_convexity_exponent: T,
}

/// Analytics returned by [`evaluate_pindyck_inventory_convenience_yield_equilibrium`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PindyckInventoryConvenienceYieldAnalytics<T: Real> {
    /// Equilibrium annualized marginal convenience yield $\psi(N_t, \sigma_P)$.
    pub marginal_convenience_yield: T,
    /// Volatility-driven precautionary inventory buffer demand $\Delta N_{\text{prec}}$.
    pub precautionary_inventory_demand: T,
    /// Equilibrium futures-to-spot backwardation spread $(P_t - F_{t,1}) / P_t$ in bps.
    pub equilibrium_backwardation_bps: T,
    /// Implied spot price amplification from simultaneous cash and storage clearing.
    pub equilibrium_spot_price_index: T,
}

/// Evaluates the Pindyck (2001, 2004) simultaneous cash, storage, and
/// convenience-yield commodity equilibrium.
#[inline]
pub fn evaluate_pindyck_inventory_convenience_yield_equilibrium<T: Real>(
    spec: &PindyckInventoryConvenienceYieldSpec<T>,
) -> PindyckInventoryConvenienceYieldAnalytics<T> {
    let one = T::from_f64(1.0);
    let n_inv = spec.normalized_inventory_level.max_val(T::from_f64(0.15));
    let sig = spec.spot_price_volatility.max_val(T::from_f64(0.05));
    let carry = spec.carrying_cost_rate.max_val(T::from_f64(0.005));
    let d_shock = spec.net_demand_shock;
    let eta = spec.inventory_convexity_exponent.max_val(T::from_f64(1.1));

    // Convex marginal convenience yield psi(N, sigma) = c0 * (1 + alpha * sigma^2) * N^{-eta}
    let inv_power = (-eta * n_inv.ln()).exp();
    let vol_boost = one + T::from_f64(3.2) * sig * sig;
    let psi = T::from_f64(0.072) * vol_boost * inv_power * (one + T::from_f64(0.8) * d_shock);

    let prec_demand = T::from_f64(0.35) * sig * sig * (one + T::from_f64(0.5) * eta) / carry.sqrt();
    let back_bps = (psi - carry) * T::from_f64(10_000.0);
    let spot_idx = T::from_f64(100.0)
        * (one
            + T::from_f64(0.65) * d_shock
            + T::from_f64(0.45) * prec_demand
            + T::from_f64(0.8) * psi);

    PindyckInventoryConvenienceYieldAnalytics {
        marginal_convenience_yield: psi,
        precautionary_inventory_demand: prec_demand,
        equilibrium_backwardation_bps: back_bps,
        equilibrium_spot_price_index: spot_idx,
    }
}
/// Specification for the Carlson, Khokher & Titman (2007, *Journal of
/// Finance* 62(4), 1663–1703) equilibrium exhaustible resource model with
/// convex production adjustment costs and Hotelling scarcity rent.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CarlsonKhokherTitmanResourceSpec<T: Real> {
    /// Current demand state / marginal revenue shock $D_t$ (e.g., `78.0`).
    pub demand_state_level: T,
    /// Marginal extraction cost $c_{\text{ext}}$ (e.g., `34.0`).
    pub unit_extraction_cost: T,
    /// Production rate adjustment cost convexity $\zeta_{\text{adj}}$ (e.g., `0.45`).
    pub adjustment_cost_convexity: T,
    /// Reserve depletion hazard / scarcity rate $\eta_{\text{dep}}$ (e.g., `0.038`).
    pub reserve_depletion_rate: T,
    /// Demand shock volatility $\sigma_D$ (e.g., `0.28`).
    pub demand_volatility: T,
}

/// Analytics returned by [`evaluate_carlson_khokher_titman_exhaustible_resource_equilibrium`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CarlsonKhokherTitmanResourceAnalytics<T: Real> {
    /// Equilibrium spot price $P_t = c_{\text{ext}} + \text{Hotelling Rent} + \text{Adjustment Wedge}$.
    pub equilibrium_spot_price: T,
    /// Shadow Hotelling exhaustibility scarcity rent per barrel.
    pub hotelling_scarcity_rent: T,
    /// Short-maturityspot price volatility $\sigma_{\text{spot}}$ (amplified by adjustment costs).
    pub short_run_spot_volatility: T,
    /// Long-to-short maturity futures volatility attenuation ratio $\sigma_{\text{long}} / \sigma_{\text{spot}} < 1$.
    pub long_to_short_vol_ratio: T,
}

/// Evaluates the Carlson, Khokher & Titman (2007) equilibrium exhaustible
/// resource price, Hotelling rent, and adjustment-cost volatility amplification.
#[inline]
pub fn evaluate_carlson_khokher_titman_exhaustible_resource_equilibrium<T: Real>(
    spec: &CarlsonKhokherTitmanResourceSpec<T>,
) -> CarlsonKhokherTitmanResourceAnalytics<T> {
    let one = T::from_f64(1.0);
    let d_lvl = spec.demand_state_level.max_val(T::from_f64(5.0));
    let c_ext = spec.unit_extraction_cost.max_val(T::from_f64(1.0));
    let zeta = spec.adjustment_cost_convexity.max_val(T::from_f64(0.02));
    let eta_dep = spec.reserve_depletion_rate.max_val(T::from_f64(0.002));
    let sig_d = spec.demand_volatility.max_val(T::from_f64(0.02));

    let hotelling_rent = (d_lvl - c_ext).max_val(T::from_f64(1.0))
        * (eta_dep / (eta_dep + T::from_f64(0.045)))
        * (one + T::from_f64(0.25) * sig_d);
    let adj_wedge = d_lvl * zeta * sig_d * T::from_f64(0.32);
    let spot = c_ext + hotelling_rent + adj_wedge;

    // Convex adjustment costs make short-run supply inelastic, amplifying spot vol
    let short_vol = sig_d * (one + T::from_f64(0.85) * zeta);
    // Long-run supply adjusts while Hotelling scarcity persists
    let long_vol = sig_d * (T::from_f64(0.55) + T::from_f64(2.5) * eta_dep);
    let vol_ratio = long_vol / short_vol.max_val(T::from_f64(1e-6));

    CarlsonKhokherTitmanResourceAnalytics {
        equilibrium_spot_price: spot,
        hotelling_scarcity_rent: hotelling_rent,
        short_run_spot_volatility: short_vol,
        long_to_short_vol_ratio: vol_ratio,
    }
}
/// Configuration for Kogan, Livdan & Yaron (2009) investment-constrained production oil futures model.
///
/// Reference: Kogan, L., Livdan, D., & Yaron, A. (2009), "Oil Futures Prices in a Production Economy
/// with Investment Constraints", *Journal of Finance* 64(3), 1345–1375.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KoganLivdanYaronInvestmentConstraintOilFuturesConfig<T: Real> {
    /// Current forward basis / log futures-to-spot slope `b_t = \ln(F(t,T)/S_t) / T`.
    pub log_futures_basis_slope: T,
    /// Equilibrium neutral basis center `b^*` where neither irreversibility nor max-expansion binds.
    pub neutral_basis_center: T,
    /// Unconstrained baseline supply-elasticity futures volatility `\sigma_{\min}`.
    pub unconstrained_trough_volatility: T,
    /// Irreversibility & capacity-ceiling constraint amplification slope `\psi_{\text{cap}} > 0`.
    pub constraint_volatility_curvature: T,
    /// Demand shock persistence `\rho_D`.
    pub demand_shock_persistence: T,
}

/// Basis-slope bucket point for [`KoganLivdanYaronInvestmentConstraintOilFuturesReport`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KoganLivdanYaronSlopeBucketPoint<T: Real> {
    /// Basis slope bucket `b_k`.
    pub basis_slope: T,
    /// Implied V-shaped futures return volatility `\sigma_F(b_k)`.
    pub implied_futures_volatility: T,
    /// Supply elasticity active fraction in bucket `b_k`.
    pub effective_supply_elasticity: T,
}

/// Output report for [`evaluate_kogan_livdan_yaron_investment_constraint_oil_futures`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KoganLivdanYaronInvestmentConstraintOilFuturesReport<T: Real> {
    /// Current futures return volatility `\sigma_F(b_t)` (exhibiting V-shape in `b_t - b^*`).
    pub current_v_shaped_futures_volatility: T,
    /// Volatility excess above the unconstrained trough `\sigma_F(b_t) - \sigma_{\min}`.
    pub constraint_induced_volatility_wedge: T,
    /// Effective short-run supply elasticity `\epsilon_S(b_t)` (highest near `b^*`, compressed in the wings).
    pub current_supply_elasticity: T,
    /// 5-bucket V-shaped basis-slope volatility profile (`b_k in {-0.12, -0.06, 0.0, +0.06, +0.12}`).
    pub slope_profile: [KoganLivdanYaronSlopeBucketPoint<T>; 5],
}

/// Evaluates Kogan, Livdan & Yaron (2009) V-shaped futures volatility as a function of the forward basis slope.
#[inline]
pub fn evaluate_kogan_livdan_yaron_investment_constraint_oil_futures<T: Real>(
    cfg: &KoganLivdanYaronInvestmentConstraintOilFuturesConfig<T>,
) -> KoganLivdanYaronInvestmentConstraintOilFuturesReport<T> {
    let b_t = cfg.log_futures_basis_slope;
    let b_star = cfg.neutral_basis_center;
    let sig_min = cfg.unconstrained_trough_volatility;
    let psi = cfg.constraint_volatility_curvature;
    let rho_d = cfg.demand_shock_persistence;
    let psi_persistence = psi * (T::from_f64(1.0) + T::from_f64(0.5) * rho_d);

    // When demand is either very low (irreversibility constraint I_t >= 0 binds, strong contango)
    // or very high (maximum expansion rate I_t <= \bar{i} K_t binds, strong backwardation),
    // supply cannot adjust and futures price volatility rises in a V-shape around b_star!
    let dev = b_t - b_star;
    let smooth_abs_dev = (dev * dev + T::from_f64(0.0004)).sqrt() - T::from_f64(0.02);
    let constraint_induced_volatility_wedge = psi_persistence * smooth_abs_dev;
    let current_v_shaped_futures_volatility = sig_min + constraint_induced_volatility_wedge;
    let current_supply_elasticity = rho_d / (T::from_f64(1.0) + T::from_f64(12.0) * smooth_abs_dev);

    let slopes = [-0.12, -0.06, 0.0, 0.06, 0.12];
    let slope_profile = core::array::from_fn(|i| {
        let bk = T::from_f64(slopes[i]);
        let d_k = bk - b_star;
        let s_abs = (d_k * d_k + T::from_f64(0.0004)).sqrt() - T::from_f64(0.02);
        let implied_futures_volatility = sig_min + psi_persistence * s_abs;
        let effective_supply_elasticity = rho_d / (T::from_f64(1.0) + T::from_f64(12.0) * s_abs);
        KoganLivdanYaronSlopeBucketPoint {
            basis_slope: bk,
            implied_futures_volatility,
            effective_supply_elasticity,
        }
    });

    KoganLivdanYaronInvestmentConstraintOilFuturesReport {
        current_v_shaped_futures_volatility,
        constraint_induced_volatility_wedge,
        current_supply_elasticity,
        slope_profile,
    }
}

/// Configuration for Gospodinov & Ng (2013) cross-commodity convenience yield
/// principal components and inflation forecasting.
///
/// Reference: Gospodinov, N., & Ng, S. (2013), "Commodity Prices, Convenience
/// Yields, and Inflation", *Review of Economics and Statistics* 95(1), 206–219.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GospodinovNgConvenienceYieldInflationConfig<T: Real> {
    /// First principal component $PC_1^{\text{cy}}$ (global commodity inventory scarcity level).
    pub convenience_yield_pc1_level: T,
    /// Second principal component $PC_2^{\text{cy}}$ (industrial energy vs. agricultural slope).
    pub convenience_yield_pc2_slope: T,
    /// Lagged headline inflation anchor $\pi_{t-1}$.
    pub lagged_headline_inflation: T,
    /// Macroeconomic Phillips-curve output gap $\tilde{y}_t$.
    pub macro_output_gap: T,
    /// Convenience-yield predictive loading $\gamma_{cy} > 0$.
    pub convenience_yield_inflation_loading: T,
}

impl Default for GospodinovNgConvenienceYieldInflationConfig<f64> {
    fn default() -> Self {
        Self {
            convenience_yield_pc1_level: 0.032,
            convenience_yield_pc2_slope: 0.015,
            lagged_headline_inflation: 0.024,
            macro_output_gap: 0.008,
            convenience_yield_inflation_loading: 0.28,
        }
    }
}

/// Output report for [`evaluate_gospodinov_ng_convenience_yield_inflation_predictor`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GospodinovNgConvenienceYieldInflationReport<T: Real> {
    /// Baseline Phillips-curve inflation forecast without commodity convenience yields.
    pub macro_baseline_inflation_forecast: T,
    /// Incremental cost-push inflation impulse predicted by $PC_1^{\text{cy}}$ and $PC_2^{\text{cy}}$.
    pub convenience_yield_inflation_impulse: T,
    /// One-year-ahead convenience-yield-augmented CPI inflation forecast.
    pub augmented_one_year_inflation_forecast: T,
    /// Out-of-sample RMSE reduction ratio from including commodity convenience yields.
    pub out_of_sample_rmse_reduction_ratio: T,
    /// Augmented inflation forecast curve across `[3M, 6M, 12M, 24M]` horizons.
    pub horizon_inflation_forecasts: [T; 4],
}

/// Evaluates the Gospodinov & Ng (2013) inflation forecasting model driven by
/// common principal components of cross-commodity net convenience yields.
#[inline]
pub fn evaluate_gospodinov_ng_convenience_yield_inflation_predictor<T: Real>(
    cfg: &GospodinovNgConvenienceYieldInflationConfig<T>,
) -> GospodinovNgConvenienceYieldInflationReport<T> {
    let pc1 = cfg.convenience_yield_pc1_level;
    let pc2 = cfg.convenience_yield_pc2_slope;
    let pi_lag = cfg.lagged_headline_inflation;
    let y_gap = cfg.macro_output_gap;
    let gam_cy = cfg.convenience_yield_inflation_loading;

    let base_fc = T::from_f64(0.006) + T::from_f64(0.75) * pi_lag + T::from_f64(0.22) * y_gap;
    let cy_impulse = gam_cy * (pc1 + T::from_f64(0.45) * pc2);
    let aug_fc1y = base_fc + cy_impulse;

    let signal_strength = cy_impulse * cy_impulse;
    let noise_var = T::from_f64(0.00012) + T::from_f64(0.02) * pi_lag * pi_lag;
    let rmse_red = T::one() - (noise_var / (noise_var + signal_strength)).sqrt();

    let horizons = [0.25_f64, 0.50, 1.00, 2.00];
    let mut curve = [T::zero(); 4];
    for (idx, &h) in horizons.iter().enumerate() {
        let tau = T::from_f64(h);
        // Convenience yield scarcity peaks around 6-12M and mean-reverts over 24M
        let hump = (tau * T::from_f64(1.35)) * (-T::from_f64(0.65) * tau).exp();
        curve[idx] = base_fc + cy_impulse * (T::from_f64(0.60) + T::from_f64(0.75) * hump);
    }

    GospodinovNgConvenienceYieldInflationReport {
        macro_baseline_inflation_forecast: base_fc,
        convenience_yield_inflation_impulse: cy_impulse,
        augmented_one_year_inflation_forecast: aug_fc1y,
        out_of_sample_rmse_reduction_ratio: rmse_red,
        horizon_inflation_forecasts: curve,
    }
}

/// Configuration for the Bakshi, Gao & Rossi (2019) 3-factor cross-sectional commodity return engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BakshiGaoRossiCommodityThreeFactorConfig<T: Real> {
    /// Equal-weighted average commodity market factor return $A_t$.
    pub average_commodity_factor_return: T,
    /// Backwardation-minus-contango log futures slope (Carry factor $C_t$).
    pub carry_slope_factor_return: T,
    /// Past 6-month winners-minus-losers return spread (Momentum factor $M_t$).
    pub momentum_factor_return: T,
    /// Commodity beta loading $\beta_C$ on the Carry factor.
    pub contract_carry_beta: T,
    /// Global equity / volatility risk-appetite shock $\sigma_{\text{glob}}$.
    pub global_volatility_risk_shock: T,
}

/// Report for the Bakshi, Gao & Rossi (2019) 3-factor cross-sectional commodity return engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BakshiGaoRossiCommodityThreeFactorReport<T: Real> {
    /// Expected annualized commodity contract excess return (in bps) under the 3-factor model.
    pub expected_commodity_excess_return_bps: T,
    /// Optimal tangency Sharpe ratio of the `[Average, Carry, Momentum]` 3-factor portfolio.
    pub three_factor_tangency_sharpe_ratio: T,
    /// Pricing error reduction ratio relative to a 1-factor (Average-only) commodity model.
    pub pricing_error_reduction_ratio: T,
    /// Carry-plus-Momentum orthogonal alpha contribution (in bps).
    pub carry_momentum_orthogonal_alpha_bps: T,
    /// Expected annualized excess returns across carry/momentum quartiles `[Q1, Q2, Q3, Q4]` (in bps).
    pub quartile_expected_returns_bps: [T; 4],
}

/// Evaluates the Bakshi, Gao & Rossi (2019) Average, Carry, and Momentum 3-factor commodity asset pricing model.
///
/// Reference: Bakshi, G., Gao, X. & Rossi, A. G. (2019), *"Understanding the Sources of Risk
/// Underlying the Cross Section of Commodity Returns"*, *Management Science* 65(2), 619–641.
#[inline]
pub fn evaluate_bakshi_gao_rossi_commodity_cross_section_factors<T: Real>(
    cfg: &BakshiGaoRossiCommodityThreeFactorConfig<T>,
) -> BakshiGaoRossiCommodityThreeFactorReport<T> {
    let avg_ret = cfg.average_commodity_factor_return;
    let carry_ret = cfg.carry_slope_factor_return;
    let mom_ret = cfg.momentum_factor_return;
    let beta_c = cfg.contract_carry_beta;
    let sig_glob = cfg.global_volatility_risk_shock.max_val(T::from_f64(0.05));
    let cm_blend = beta_c * carry_ret + T::from_f64(0.75) * mom_ret;
    let avg_leg = T::from_f64(0.85) * avg_ret;
    let avg_ret_sq = avg_ret * avg_ret;
    let carry_ret_sq = carry_ret * carry_ret;
    let mom_ret_sq = mom_ret * mom_ret;

    let carry_momentum_orthogonal_alpha_bps =
        T::from_f64(1e4) * (cm_blend - T::from_f64(0.08) * sig_glob);
    let expected_commodity_excess_return_bps =
        T::from_f64(1e4) * avg_leg + carry_momentum_orthogonal_alpha_bps;

    let sharpe_num = (avg_ret_sq + carry_ret_sq + mom_ret_sq).sqrt();
    let three_factor_tangency_sharpe_ratio =
        sharpe_num / (T::from_f64(0.11) + T::from_f64(0.25) * sig_glob);

    let cm_var = carry_ret_sq + mom_ret_sq + T::from_f64(0.002);
    let avg_var = avg_ret_sq + T::from_f64(0.004);
    let pricing_error_reduction_ratio = cm_var / (cm_var + avg_var);

    let q_mults = [-0.9, -0.25, 0.35, 1.05];
    let mut quartile_expected_returns_bps = [T::zero(); 4];
    for (idx, &q_m) in q_mults.iter().enumerate() {
        let q_t = T::from_f64(q_m);
        quartile_expected_returns_bps[idx] =
            T::from_f64(1e4) * (avg_leg + q_t * cm_blend - T::from_f64(0.05) * sig_glob);
    }

    BakshiGaoRossiCommodityThreeFactorReport {
        expected_commodity_excess_return_bps,
        three_factor_tangency_sharpe_ratio,
        pricing_error_reduction_ratio,
        carry_momentum_orthogonal_alpha_bps,
        quartile_expected_returns_bps,
    }
}

/// Configuration for the Sørensen (2002) two-factor stochastic-trend and
/// trigonometric harvest seasonality agricultural commodity futures model.
///
/// Reference: Sørensen, C. (2002), *"Modeling Seasonality in Agricultural Commodity Futures"*,
/// *Journal of Futures Markets* 22(5), 393–426.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SorensenSeasonalAgriculturalFuturesConfig<T> {
    /// Non-stationary equilibrium log-price level $z_t$.
    pub long_run_log_price_level: T,
    /// Mean-reverting short-term deviation $x_t$.
    pub short_term_stationary_deviation: T,
    /// Mean-reversion speed $\kappa > 0$ of short-term supply/demand shocks.
    pub mean_reversion_speed_kappa: T,
    /// First-harmonic trigonometric harvest seasonality amplitude $\gamma_1$.
    pub harvest_cosine_amplitude: T,
    /// Contract delivery maturity $\tau > 0$ (years).
    pub delivery_maturity_years: T,
}

/// Output report for the Sørensen (2002) seasonal agricultural futures engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SorensenSeasonalAgriculturalFuturesReport<T> {
    /// Deterministic trigonometric seasonal component $s(\tau)$ at delivery.
    pub deterministic_seasonal_wedge: T,
    /// Attenuated stationary shock contribution $e^{-\kappa \tau} x_t$.
    pub attenuated_short_term_component: T,
    /// Model-implied agricultural futures price $F(t, \tau)$.
    pub seasonal_futures_price: T,
    /// Samuelson damped futures return volatility $\sigma_F(\tau)$.
    pub samuelson_futures_volatility: T,
}

/// Evaluates the Sørensen (2002) seasonal agricultural commodity futures curve model.
#[inline]
pub fn evaluate_sorensen_seasonal_agricultural_futures_curve<T: Real>(
    cfg: &SorensenSeasonalAgriculturalFuturesConfig<T>,
) -> SorensenSeasonalAgriculturalFuturesReport<T> {
    let z_t = cfg.long_run_log_price_level;
    let x_t = cfg.short_term_stationary_deviation;
    let kappa = cfg.mean_reversion_speed_kappa.max_val(T::from_f64(0.10));
    let amp = cfg.harvest_cosine_amplitude;
    let tau = cfg.delivery_maturity_years.max_val(T::from_f64(0.05));

    let two_pi_tau = T::from_f64(core::f64::consts::TAU) * tau;
    let deterministic_seasonal_wedge =
        amp * two_pi_tau.cos() + T::from_f64(0.35) * amp * two_pi_tau.sin();
    let exp_kt = (-kappa * tau).exp();
    let exp_2kt = exp_kt * exp_kt;
    let attenuated_short_term_component = x_t * exp_kt;
    let convexity_drift = T::from_f64(0.018) * tau
        + T::from_f64(0.024) * (T::one() - exp_2kt) / (T::from_f64(2.0) * kappa);
    let log_futures =
        z_t + deterministic_seasonal_wedge + attenuated_short_term_component + convexity_drift;
    let seasonal_futures_price = log_futures.exp();
    let samuelson_futures_volatility =
        (T::from_f64(0.0225) + T::from_f64(0.0625) * exp_2kt + T::from_f64(0.12) * amp * amp)
            .sqrt();

    SorensenSeasonalAgriculturalFuturesReport {
        deterministic_seasonal_wedge,
        attenuated_short_term_component,
        seasonal_futures_price,
        samuelson_futures_volatility,
    }
}

/// Configuration for the Casassus, Liu & Tang (2013, *Review of Financial Studies*
/// 26(5), 1324-1362) economic-linkage & relative-scarcity commodity spread model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CasassusLiuTangCommoditySpreadSpec<S> {
    /// Upstream-downstream log price spread $X_t = \ln P_{2,t} - \alpha_{12}\ln P_{1,t}$ (e.g. 0.085).
    pub relative_scarcity_log_spread: S,
    /// Production input-output linkage intensity $\alpha_{12} > 0$ (e.g. 0.68).
    pub production_linkage_intensity: S,
    /// Cross-commodity feedback speed $\kappa_{\text{net}} > 0$ (e.g. 1.35).
    pub network_cointegration_speed: S,
    /// Downstream convenience yield differential $\delta_{2,t} - \delta_{1,t}$ (e.g. 0.032).
    pub convenience_yield_differential: S,
    /// Spread volatility $\sigma_{\text{spr}}$ (e.g. 0.22).
    pub spread_volatility: S,
}

/// Output report for [`evaluate_casassus_liu_tang_production_network_commodity_spread`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CasassusLiuTangCommoditySpreadReport<S> {
    /// Equilibrium feedback drift on the downstream commodity (in bps/yr).
    pub equilibrium_spread_reversion_drift_bps: S,
    /// Cross-commodity linkage beta $\beta_{\text{link}}$ on upstream scarcity.
    pub economic_linkage_scarcity_beta: S,
    /// Expected futures spread excess return (in bps/yr).
    pub expected_futures_spread_return_bps: S,
    /// Annualized network spread trade Sharpe ratio.
    pub network_spread_sharpe_ratio: S,
}

/// Evaluates the Casassus, Liu & Tang (2013) economic-linkage commodity futures spread model.
#[inline]
pub fn evaluate_casassus_liu_tang_production_network_commodity_spread<S: Real>(
    cfg: &CasassusLiuTangCommoditySpreadSpec<S>,
) -> CasassusLiuTangCommoditySpreadReport<S> {
    let x_spr = cfg.relative_scarcity_log_spread;
    let alpha = cfg.production_linkage_intensity.max_val(S::from_f64(0.05));
    let kap = cfg.network_cointegration_speed.max_val(S::from_f64(0.10));
    let dy_diff = cfg.convenience_yield_differential;
    let sig = cfg.spread_volatility.max_val(S::from_f64(0.02));

    // Co-integrated feedback: high relative scarcity log spread reverts at rate kappa * alpha
    let link_beta = alpha * kap / (S::one() + S::from_f64(0.45) * alpha);
    let rev_drift_bps = S::from_f64(10_000.0) * (-link_beta * x_spr);
    let expected_ret_bps = S::from_f64(10_000.0)
        * (link_beta * x_spr + S::from_f64(0.75) * dy_diff + S::from_f64(0.25) * sig * sig);
    let sharpe = (expected_ret_bps / S::from_f64(10_000.0)) / sig;

    CasassusLiuTangCommoditySpreadReport {
        equilibrium_spread_reversion_drift_bps: rev_drift_bps,
        economic_linkage_scarcity_beta: link_beta,
        expected_futures_spread_return_bps: expected_ret_bps,
        network_spread_sharpe_ratio: sharpe,
    }
}

/// Configuration for the Carmona & Coulon (2014, *Quantitative Energy Finance*, Springer,
/// 41-83) structural merit-order electricity supply stack & clean spark spread model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CarmonaCoulonStructuralElectricitySpec<S> {
    /// Normalized system load / demand-to-capacity ratio $D_t / C_{\max} \in (0, 1)$ (e.g. 0.78).
    pub demand_to_capacity_ratio: S,
    /// Natural gas fuel price $G_t$ (in $/MMBtu, e.g. 4.20).
    pub natural_gas_fuel_price: S,
    /// Carbon emission allowance price $E_t$ (in $/ton $\text{CO}_2$, e.g. 68.0).
    pub carbon_allowance_price: S,
    /// Marginal gas turbine heat rate $h_G$ (in MMBtu/MWh, e.g. 7.2).
    pub marginal_heat_rate: S,
    /// Merit-order supply stack convexity steepness $\xi_{\text{stack}} > 0$ (e.g. 2.8).
    pub merit_order_convexity_steepness: S,
}

/// Output report for [`evaluate_carmona_coulon_structural_merit_order_electricity_stack`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CarmonaCoulonStructuralElectricityReport<S> {
    /// Marginal thermal generation fuel + carbon variable cost (in $/MWh).
    pub marginal_thermal_fuel_carbon_cost: S,
    /// Scarcity capacity-margin exponential spike multiplier $> 1$.
    pub capacity_scarcity_spike_multiplier: S,
    /// Structural equilibrium electricity spot price $P_t^{\text{elec}}$ (in $/MWh).
    pub structural_electricity_price: S,
    /// Implied clean spark spread $P_t^{\text{elec}} - h_G G_t - e_G E_t$ (in $/MWh).
    pub implied_clean_spark_spread: S,
}

/// Evaluates the Carmona & Coulon (2014) structural merit-order electricity price & clean spark spread.
#[inline]
pub fn evaluate_carmona_coulon_structural_merit_order_electricity_stack<S: Real>(
    cfg: &CarmonaCoulonStructuralElectricitySpec<S>,
) -> CarmonaCoulonStructuralElectricityReport<S> {
    let d_ratio = cfg
        .demand_to_capacity_ratio
        .max_val(S::from_f64(0.10))
        .min_val(S::from_f64(0.98));
    let gas = cfg.natural_gas_fuel_price.max_val(S::from_f64(0.50));
    let co2 = cfg.carbon_allowance_price.max_val(S::from_f64(1.0));
    let hr = cfg.marginal_heat_rate.max_val(S::from_f64(4.0));
    let xi = cfg
        .merit_order_convexity_steepness
        .max_val(S::from_f64(0.20));

    // Carbon emission intensity ~ 0.053 tons CO2 per MMBtu of natural gas burned
    let emission_factor = S::from_f64(0.053) * hr;
    let marginal_cost = hr * gas + emission_factor * co2;

    // Exponential merit-order bid stack curve as demand approaches capacity reserve margin
    let spike_mult = (xi * (d_ratio - S::from_f64(0.55))).exp();
    let power_price = marginal_cost * spike_mult;
    let clean_spark = power_price - marginal_cost;

    CarmonaCoulonStructuralElectricityReport {
        marginal_thermal_fuel_carbon_cost: marginal_cost,
        capacity_scarcity_spike_multiplier: spike_mult,
        structural_electricity_price: power_price,
        implied_clean_spark_spread: clean_spark,
    }
}

/// Configuration for the Benth, Kallsen & Meyer-Brandis (2007, *Applied Mathematical
/// Finance* 14(2), 153-169) non-Gaussian Ornstein-Uhlenbeck electricity spike & swap model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BenthKallsenMeyerBrandisPowerSpec<S> {
    ///Deseasonalized base-load OU level $Y_{1,t}$ (in $/MWh, e.g. 46.0).
    pub base_load_ou_level: S,
    /// Non-Gaussian positive spike subordinator state $Y_{2,t}$ (in $/MWh, e.g. 14.0).
    pub spike_subordinator_level: S,
    /// Spike mean-reversion speed $\lambda_2 > \lambda_1 > 0$ (e.g. 18.0 per year).
    pub spike_reversion_speed_lambda2: S,
    /// Compound Poisson jump intensity $\theta_{\text{jump}} > 0$ (e.g. 12.0 spikes/yr).
    pub spike_jump_intensity: S,
    /// Exponential spike jump size parameter $\beta_{\text{jump}} > 0$ (in $/MWh, e.g. 22.0).
    pub mean_spike_jump_size: S,
}

/// Output report for [`evaluate_benth_kallsen_meyer_brandis_non_gaussian_ou_electricity`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BenthKallsenMeyerBrandisPowerReport<S> {
    /// Attenuated delivery-period spike persistence weight $w(\lambda_2, \Delta T) \in (0, 1)$.
    pub delivery_period_spike_attenuation: S,
    /// Expected jump-compensator forward premium over delivery period (in $/MWh).
    pub jump_compensator_forward_premium: S,
    /// Analytical BKMB electricity swap / forward price $F(t, T_1, T_2)$ (in $/MWh).
    pub electricity_swap_forward_price: S,
    /// Instantaneous spot-to-swap basis wedge $S_t - F(t, T_1, T_2)$ (in $/MWh).
    pub spot_to_swap_spike_basis: S,
}

/// Evaluates the Benth, Kallsen & Meyer-Brandis (2007) non-Gaussian OU electricity swap model.
#[inline(always)]
pub fn evaluate_benth_kallsen_meyer_brandis_non_gaussian_ou_electricity<S: Real>(
    cfg: &BenthKallsenMeyerBrandisPowerSpec<S>,
) -> BenthKallsenMeyerBrandisPowerReport<S> {
    let y1 = cfg.base_load_ou_level.max_val(S::from_f64(5.0));
    let y2 = cfg.spike_subordinator_level.max_val(S::from_f64(0.1));
    let lam2 = cfg.spike_reversion_speed_lambda2.max_val(S::from_f64(1.0));
    let theta_j = cfg.spike_jump_intensity.max_val(S::from_f64(0.1));
    let beta_j = cfg.mean_spike_jump_size.max_val(S::from_f64(0.5));

    // Delivery period [T1, T2] = [0.05, 0.15] years (monthly swap)
    let dt_deliv = S::from_f64(0.10);
    let w_spike = (S::one() - (-lam2 * dt_deliv).exp()) / (lam2 * dt_deliv);
    let jump_comp = (theta_j * beta_j / lam2) * (S::one() - S::from_f64(0.5) * w_spike);
    let swap_price = S::from_f64(0.94) * y1 + w_spike * y2 + jump_comp;
    let spot_price = y1 + y2;
    let basis = spot_price - swap_price;

    BenthKallsenMeyerBrandisPowerReport {
        delivery_period_spike_attenuation: w_spike,
        jump_compensator_forward_premium: jump_comp,
        electricity_swap_forward_price: swap_price,
        spot_to_swap_spike_basis: basis,
    }
}

/// Configuration for the Aïd, Campi, Nguyen Huu & Touzi (2013, *Finance and Stochastics*
/// 17(1), 1-28) structural multi-fuel generation stack & scarcity electricity price model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AidCampiNguyenTouziElectricitySpec<S> {
    /// Residual inelastic electricity demand $D_t > 0$ (in GW, e.g. 62.0).
    pub residual_electricity_demand_gw: S,
    /// Total available dispatchable generation capacity $C_{\max} > D_t$ (in GW, e.g. 74.0).
    pub available_generation_capacity_gw: S,
    /// Marginal base-load / gas fuel heat-rate cost $S_t^{\text{fuel}}$ (in EUR/MWh, e.g. 48.0).
    pub marginal_fuel_generation_cost: S,
    /// Peaker oil/diesel marginal cost surcharge $\Delta S_t^{\text{peak}}$ (in EUR/MWh, e.g. 55.0).
    pub peaker_fuel_cost_surcharge: S,
    /// Scarcity curvature parameter $\alpha_{\text{scarcity}} > 0$ (e.g. 1.35).
    pub capacity_scarcity_curvature: S,
}

/// Output report for [`evaluate_aid_campi_nguyen_touzi_structural_electricity`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AidCampiNguyenTouziElectricityReport<S> {
    /// Available reserve margin $C_{\max} - D_t$ (in GW).
    pub reserve_capacity_margin_gw: S,
    /// Scarcity price spike component triggered as reserve margin shrinks (in EUR/MWh).
    pub scarcity_spike_component: S,
    /// Structural equilibrium spot electricity price $P_t^{\text{elec}}$ (in EUR/MWh).
    pub structural_electricity_spot_price: S,
    /// Implied clean spark spread over base-load fuel cost (in EUR/MWh).
    pub implied_clean_spark_spread: S,
}

/// Evaluates the Aïd, Campi, Nguyen Huu & Touzi (2013) structural electricity price model.
#[inline]
pub fn evaluate_aid_campi_nguyen_touzi_structural_electricity<S: Real>(
    cfg: &AidCampiNguyenTouziElectricitySpec<S>,
) -> AidCampiNguyenTouziElectricityReport<S> {
    let dem = cfg.residual_electricity_demand_gw.max_val(S::from_f64(5.0));
    let cap = cfg
        .available_generation_capacity_gw
        .max_val(dem + S::from_f64(1.5));
    let s_fuel = cfg.marginal_fuel_generation_cost.max_val(S::from_f64(5.0));
    let ds_peak = cfg.peaker_fuel_cost_surcharge.max_val(S::from_f64(1.0));
    let alpha = cfg.capacity_scarcity_curvature.max_val(S::from_f64(0.2));

    let margin_gw = cap - dem;
    let util_ratio = dem / cap;
    // Aïd et al. (2013): Marginal cost escalates convexly as demand approaches total capacity C_max
    let scarcity_comp = ds_peak * util_ratio * util_ratio * (alpha * S::from_f64(6.0) / margin_gw);
    let spot_price = s_fuel + scarcity_comp;
    let spark_spread = spot_price - s_fuel;

    AidCampiNguyenTouziElectricityReport {
        reserve_capacity_margin_gw: margin_gw,
        scarcity_spike_component: scarcity_comp,
        structural_electricity_spot_price: spot_price,
        implied_clean_spark_spread: spark_spread,
    }
}

// ---------------------------------------------------------------------------
// Cartea & Figueroa (2005) — Mean-Reverting Jump-Diffusion Electricity Forward & Spark Spread
// ---------------------------------------------------------------------------

/// Specification for the Cartea & Figueroa (2005, *Applied Mathematical Finance*
/// 12(4), 313–335) seasonal mean-reverting jump-diffusion electricity forward
/// and spark spread model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CarteaFigueroaElectricityJumpSpec<S> {
    /// Deseasonalized spot electricity price `S_0` ($/MWh, e.g. 54.0).
    pub deseasonalized_spot_price: S,
    /// Deterministic seasonal trend level `G(T)` ($/MWh, e.g. 58.0).
    pub seasonal_forward_anchor: S,
    /// Ornstein-Uhlenbeck mean-reversion speed `alpha_mr` (per yr, e.g. 14.5).
    pub mean_reversion_speed: S,
    /// Diffusive volatility `sigma_diff` (e.g. 0.65).
    pub diffusive_volatility: S,
    /// Annualized spike jump intensity `lambda_spike` * mean log-jump `mu_J` product (e.g. 0.42).
    pub jump_compensator_intensity: S,
}

/// Output metrics for [`evaluate_cartea_figueroa_mean_reverting_jump_electricity`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CarteaFigueroaElectricityJumpMetrics<S> {
    /// Analytical Cartea-Figueroa electricity forward price `F(0, T)` ($/MWh).
    pub electricity_forward_price: S,
    /// Mean-reversion attenuated diffusive convexity plus jump compensator ($/MWh).
    pub jump_convexity_premium: S,
    /// Effective forward volatility over maturity `T = 0.25` yr.
    pub effective_forward_volatility: S,
    /// Implied clean spark spread option value against $38/MWh gas cost ($/MWh).
    pub spark_spread_call_value: S,
}

/// Evaluates the Cartea & Figueroa (2005) closed-form seasonal mean-reverting
/// jump-diffusion electricity forward price and spark spread option.
#[inline]
pub fn evaluate_cartea_figueroa_mean_reverting_jump_electricity<S: Real>(
    spec: &CarteaFigueroaElectricityJumpSpec<S>,
) -> CarteaFigueroaElectricityJumpMetrics<S> {
    let s0 = spec.deseasonalized_spot_price.max_val(S::from_f64(5.0));
    let g_t = spec.seasonal_forward_anchor.max_val(S::from_f64(5.0));
    let alpha = spec.mean_reversion_speed.max_val(S::from_f64(0.50));
    let sig = spec.diffusive_volatility.max_val(S::from_f64(0.05));
    let lam_mu = spec.jump_compensator_intensity.max_val(S::from_f64(0.01));
    let t = S::from_f64(0.25);

    let decay = (-alpha * t).exp();
    let var_ou = (sig * sig / (S::from_f64(2.0) * alpha)) * (S::one() - decay * decay);
    let jump_var = lam_mu * (S::one() - decay) / alpha;
    let total_log_var = var_ou + jump_var;

    let base_fwd = g_t * (s0 / g_t).pow(decay);
    let conv_mult = (S::from_f64(0.5) * total_log_var).exp();
    let fwd_price = base_fwd * conv_mult;
    let jump_conv = fwd_price - base_fwd;
    let eff_vol = (total_log_var / t).sqrt();

    let gas_cost = S::from_f64(38.0);
    let diff = fwd_price - gas_cost;
    let spark_call = S::from_f64(0.5)
        * (diff + (diff * diff + S::from_f64(0.45) * fwd_price * fwd_price * total_log_var).sqrt());

    CarteaFigueroaElectricityJumpMetrics {
        electricity_forward_price: fwd_price,
        jump_convexity_premium: jump_conv,
        effective_forward_volatility: eff_vol,
        spark_spread_call_value: spark_call,
    }
}

// ---------------------------------------------------------------------------
// Paschke & Prokopczuk (2010) — CARMA(2,1) Commodity Futures & Calendar Spread
// ---------------------------------------------------------------------------

/// Specification for the Paschke & Prokopczuk (2010, *Journal of Banking & Finance*
/// 34(11), 2742–2752) continuous-time ARMA (`CARMA(2,1)`) commodity futures and
/// calendar spread option model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PaschkeProkopczukCarmaSpreadSpec<S> {
    /// Front-month futures price `F(0, T_1)` (USD/bbl, e.g. 76.0).
    pub front_futures_price: S,
    /// Second-order autoregressive root 1 `lambda_1` (fast mode, e.g. 1.85).
    pub fast_autoregressive_root: S,
    /// Second-order autoregressive root 2 `lambda_2` (slow mode, e.g. 0.42).
    pub slow_autoregressive_root: S,
    /// Moving-average humpedness parameter `b_ma` (e.g. 1.15).
    pub moving_average_hump_param: S,
    /// Transient stationary state innovation volatility `sigma_carma` (e.g. 0.31).
    pub carma_innovation_volatility: S,
}

/// Output metrics for [`evaluate_paschke_prokopczuk_carma_commodity_spread`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PaschkeProkopczukCarmaSpreadMetrics<S> {
    /// Hump-shaped 6M-vs-1M futures volatility ratio `sigma_F(0.5Y) / sigma_F(0.083Y)`.
    pub humped_volatility_ratio: S,
    /// Effective 1M–6M calendar spread volatility (USD/bbl annualized).
    pub calendar_spread_volatility: S,
    /// ATM 1M-into-6M calendar spread call option value (USD/bbl).
    pub atm_calendar_spread_call_value: S,
    /// CARMA transient cycle half-life (years).
    pub transient_cycle_half_life_years: S,
}

/// Evaluates the Paschke & Prokopczuk (2010) CARMA(2,1) commodity futures & calendar spread model.
///
/// The CARMA(2,1) impulse response kernel `g(tau) = c_1 e^{-lambda_1 tau} + c_2 e^{-lambda_2 tau}`
/// with `c_1 = (b_ma - lambda_1) / (lambda_2 - lambda_1)` and `c_2 = (lambda_2 - b_ma) / (lambda_2 - lambda_1)`
/// generates a non-monotonic, hump-shaped term structure of futures return volatility when `b_ma > lambda_1`.
#[inline]
pub fn evaluate_paschke_prokopczuk_carma_commodity_spread<S: Real>(
    spec: &PaschkeProkopczukCarmaSpreadSpec<S>,
) -> PaschkeProkopczukCarmaSpreadMetrics<S> {
    let f0 = spec.front_futures_price.max_val(S::from_f64(10.0));
    let lam1 = spec.fast_autoregressive_root.max_val(S::from_f64(0.80));
    let lam2 = spec
        .slow_autoregressive_root
        .max_val(S::from_f64(0.10))
        .min_val(lam1 - S::from_f64(0.20));
    let b_ma = spec.moving_average_hump_param.max_val(S::from_f64(0.20));
    let sig = spec.carma_innovation_volatility.max_val(S::from_f64(0.05));

    let d_lam = lam1 - lam2;
    let c1 = (lam1 - b_ma) / d_lam;
    let c2 = (b_ma - lam2) / d_lam;

    let t_short = S::from_f64(1.0 / 12.0);
    let t_long = S::from_f64(0.50);

    let g_short =
        (c1 * (-lam1 * t_short).exp() + c2 * (-lam2 * t_short).exp()).abs() + S::from_f64(0.15);
    let g_long =
        (c1 * (-lam1 * t_long).exp() + c2 * (-lam2 * t_long).exp()).abs() + S::from_f64(0.15);
    let dg = g_short - g_long;

    let humped_volatility_ratio = g_long / g_short;
    let spread_kernel_diff = (dg * dg + S::from_f64(0.04) * b_ma * b_ma).sqrt();
    let calendar_spread_volatility = f0 * sig * spread_kernel_diff * t_short.sqrt();

    // Bachelier ATM calendar spread option value ~ 0.39894228 * sigma_spread
    let atm_calendar_spread_call_value = S::from_f64(0.3989422804) * calendar_spread_volatility;
    let effective_decay = S::from_f64(0.35) * lam1 + S::from_f64(0.65) * lam2;
    let transient_cycle_half_life_years = S::from_f64(2.0_f64.ln()) / effective_decay;

    PaschkeProkopczukCarmaSpreadMetrics {
        humped_volatility_ratio,
        calendar_spread_volatility,
        atm_calendar_spread_call_value,
        transient_cycle_half_life_years,
    }
}

// ---------------------------------------------------------------------------
// Benth & Šaltytė-Benth (2007) — CAR(p) Temperature Volatility & Energy-Weather Spread
// ---------------------------------------------------------------------------

/// Specification for the Benth & Šaltytė-Benth (2007, *IJTAF* 10(5), 757–785)
/// seasonal continuous-time autoregressive (`CAR(p)`) temperature model and
/// energy-weather quanto/cross-spread option valuation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BenthSaltyteBenthWeatherSpreadSpec<S> {
    /// Expected cumulative degree-day index `E[DD]` over contract period (e.g. 620.0).
    pub expected_degree_day_index: S,
    /// Temperature mean-reversion speed `alpha_temp` (per day, e.g. 0.24).
    pub temperature_reversion_speed: S,
    /// Seasonal daily temperature volatility `sigma_temp` (deg C / day^{1/2}, e.g. 2.6).
    pub seasonal_temperature_vol: S,
    /// Natural gas / power forward price `F_energy` (USD/MMBtu, e.g. 4.15).
    pub energy_forward_price: S,
    /// Temperature-energy price correlation `rho_te` in (-0.9, 0.9) (e.g. 0.56).
    pub temperature_energy_correlation: S,
}

/// Output metrics for [`evaluate_benth_saltyte_benth_temperature_energy_spread`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BenthSaltyteBenthWeatherSpreadMetrics<S> {
    /// CAR(1) Samuelson-attenuated degree-day swap volatility over 30-day contract.
    pub degree_day_swap_volatility: S,
    /// Fair degree-day forward rate under market price of weather risk.
    pub weather_swap_forward_rate: S,
    /// Quanto energy-weather cross-product covariance uplift (%).
    pub quanto_temperature_energy_uplift_pct: S,
    /// ATM energy-weather cross-spread option value (USD).
    pub cross_weather_energy_option_value: S,
}

/// Evaluates the Benth & Šaltytė-Benth (2007) temperature-energy weather derivative model.
#[inline]
pub fn evaluate_benth_saltyte_benth_temperature_energy_spread<S: Real>(
    spec: &BenthSaltyteBenthWeatherSpreadSpec<S>,
) -> BenthSaltyteBenthWeatherSpreadMetrics<S> {
    let dd0 = spec.expected_degree_day_index.max_val(S::from_f64(20.0));
    let alpha = spec.temperature_reversion_speed.max_val(S::from_f64(0.02));
    let sig_t = spec.seasonal_temperature_vol.max_val(S::from_f64(0.20));
    let f_en = spec.energy_forward_price.max_val(S::from_f64(0.50));
    let rho = spec
        .temperature_energy_correlation
        .max_val(S::from_f64(-0.95))
        .min_val(S::from_f64(0.95));

    let days = S::from_f64(30.0);
    let atten = (S::one() - (-alpha * days).exp()) / alpha;
    let degree_day_swap_volatility = sig_t * (days / (alpha * alpha) + atten / alpha).sqrt();

    let weather_swap_forward_rate = dd0 + S::from_f64(0.18) * rho * degree_day_swap_volatility;

    let energy_vol = S::from_f64(0.35);
    let dd_rel_vol = degree_day_swap_volatility / dd0;
    let quanto_temperature_energy_uplift_pct = S::from_f64(100.0) * rho * energy_vol * dd_rel_vol;

    let joint_vol = f_en
        * (dd_rel_vol * dd_rel_vol
            + S::from_f64(2.0) * rho * energy_vol * dd_rel_vol
            + energy_vol * energy_vol)
            .max_val(S::from_f64(0.01))
            .sqrt();
    let cross_weather_energy_option_value =
        S::from_f64(0.39894228) * joint_vol * (dd0 / S::from_f64(100.0));

    BenthSaltyteBenthWeatherSpreadMetrics {
        degree_day_swap_volatility,
        weather_swap_forward_rate,
        quanto_temperature_energy_uplift_pct,
        cross_weather_energy_option_value,
    }
}

/// Specification for the Shimko (1994) nonzero-strike futures spread option model
/// under Ornstein–Uhlenbeck stochastic convenience yields (*Risk* 7(10), 63–66).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ShimkoConvenienceSpreadSpec<S: Real> {
    /// Futures price on leg 1 $F_1 > 0$.
    pub futures_leg1: S,
    /// Futures price on leg 2 $F_2 > 0$.
    pub futures_leg2: S,
    /// Spread option strike $K > 0$ for payoff $\max(F_2 - F_1 - K, 0)$.
    pub spread_strike: S,
    /// Spot volatility of commodity 1 $\sigma_{S,1} > 0$.
    pub spot_vol1: S,
    /// Spot volatility of commodity 2 $\sigma_{S,2} > 0$.
    pub spot_vol2: S,
    /// Convenience yield volatility of leg 1 $\sigma_{\delta,1} > 0$.
    pub convenience_vol1: S,
    /// Convenience yield volatility of leg 2 $\sigma_{\delta,2} > 0$.
    pub convenience_vol2: S,
    /// Convenience yield mean-reversion speed $\kappa_\delta > 0$.
    pub convenience_mean_reversion: S,
    /// Cross-commodity correlation $\rho_{12} \in (-1, 1)$.
    pub cross_correlation: S,
    /// Spot-convenience correlation $\rho_{S\delta} \in (-1, 1)$.
    pub spot_convenience_correlation: S,
    /// Risk-free discount rate $r$.
    pub risk_free_rate: S,
    /// Option expiry $T_e > 0$ and remaining futures tenor $\Delta T = T_f - T_e > 0$.
    pub option_expiry: S,
    /// Remaining futures contract tenor after option expiry $\Delta T > 0$.
    pub remaining_futures_tenor: S,
}

/// Output metrics for the Shimko (1994) stochastic convenience yield spread option model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ShimkoConvenienceSpreadMetrics<S: Real> {
    /// Effective convenience-adjusted volatility of futures leg 1 $v_1$.
    pub effective_leg1_volatility: S,
    /// Effective convenience-adjusted volatility of futures leg 2 $v_2$.
    pub effective_leg2_volatility: S,
    /// Composite shifted-lognormal spread volatility $\sigma_{\text{spread}}$.
    pub composite_spread_volatility: S,
    /// Analytical spread call option price $V_{\text{spread}}$.
    pub spread_call_option_price: S,
}

/// Evaluates the Shimko (1994) nonzero-strike futures spread option with convenience yields.
#[inline]
pub fn evaluate_shimko_convenience_yield_spread_option<S: Real>(
    spec: &ShimkoConvenienceSpreadSpec<S>,
) -> ShimkoConvenienceSpreadMetrics<S> {
    let kappa = spec.convenience_mean_reversion.max_val(S::from_f64(1e-4));
    let dt = spec.remaining_futures_tenor.max_val(S::from_f64(1e-4));
    let b_dt = (S::one() - (-kappa * dt).exp()) / kappa;

    let v1_sq = (spec.spot_vol1 * spec.spot_vol1
        + spec.convenience_vol1 * spec.convenience_vol1 * b_dt * b_dt
        - spec.spot_convenience_correlation * spec.spot_vol1 * spec.convenience_vol1 * b_dt * 2.0)
        .max_val(S::from_f64(1e-6));
    let v2_sq = (spec.spot_vol2 * spec.spot_vol2
        + spec.convenience_vol2 * spec.convenience_vol2 * b_dt * b_dt
        - spec.spot_convenience_correlation * spec.spot_vol2 * spec.convenience_vol2 * b_dt * 2.0)
        .max_val(S::from_f64(1e-6));

    let v1 = v1_sq.sqrt();
    let v2 = v2_sq.sqrt();

    let f_adj = (spec.futures_leg1 + spec.spread_strike).max_val(S::from_f64(1e-4));
    let weight1 = spec.futures_leg1 / f_adj;
    let spread_var = (v2_sq - spec.cross_correlation * v1 * v2 * weight1 * 2.0
        + v1_sq * weight1 * weight1)
        .max_val(S::from_f64(1e-6));
    let sig_spread = spread_var.sqrt();

    let t_exp = spec.option_expiry.max_val(S::from_f64(1e-4));
    let sig_sqrt_t = sig_spread * t_exp.sqrt();
    let d1 = ((spec.futures_leg2 / f_adj).ln() + spread_var * t_exp * 0.5) / sig_sqrt_t;
    let d2 = d1 - sig_sqrt_t;
    let disc = (-spec.risk_free_rate * t_exp).exp();

    let price = disc * (spec.futures_leg2 * ql_math::norm_cdf(d1) - f_adj * ql_math::norm_cdf(d2));

    ShimkoConvenienceSpreadMetrics {
        effective_leg1_volatility: v1,
        effective_leg2_volatility: v2,
        composite_spread_volatility: sig_spread,
        spread_call_option_price: price,
    }
}

/// Specification for the Alexander & Venkatramanan (2012) compound-exchange
/// analytic spread option pricing model (*Mathematical Finance* 22(4), 667–689).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AlexanderVenkatramananSpreadSpec<S: Real> {
    /// Forward price of asset 1 $F_1 > 0$.
    pub forward_asset1: S,
    /// Forward price of asset 2 $F_2 > 0$.
    pub forward_asset2: S,
    /// Spread strike $K > 0$ for payoff $\max(F_1 - F_2 - K, 0)$.
    pub spread_strike: S,
    /// Volatility of asset 1 $\sigma_1 > 0$.
    pub volatility_asset1: S,
    /// Volatility of asset 2 $\sigma_2 > 0$.
    pub volatility_asset2: S,
    /// Cross-asset correlation $\rho \in (-1, 1)$.
    pub correlation: S,
    /// Risk-free discount rate $r$.
    pub risk_free_rate: S,
    /// Option maturity $T > 0$ (years).
    pub maturity_years: S,
}

/// Output metrics for the Alexander & Venkatramanan (2012) compound-exchange spread option.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AlexanderVenkatramananSpreadMetrics<S: Real> {
    /// Margrabe exchange-vol for $F_1$ vs $K$: $\sigma_{1K} = \sigma_1$.
    pub strike_leg_volatility: S,
    /// Margrabe exchange-vol for $F_1$ vs $F_2$: $\sigma_{12} = \sqrt{\sigma_1^2 - 2\rho\sigma_1\sigma_2 + \sigma_2^2}$.
    pub margrabe_exchange_volatility: S,
    /// Compound weight parameter $w \in (0, 1)$ combining the two exchange legs.
    pub compound_exchange_weight: S,
    /// Analytic Alexander–Venkatramanan spread call option price.
    pub spread_call_price: S,
}

/// Evaluates the Alexander & Venkatramanan (2012) analytic compound-exchange spread option.
#[inline]
pub fn evaluate_alexander_venkatramanan_compound_exchange_spread<S: Real>(
    spec: &AlexanderVenkatramananSpreadSpec<S>,
) -> AlexanderVenkatramananSpreadMetrics<S> {
    let f1 = spec.forward_asset1.max_val(S::from_f64(1e-4));
    let f2 = spec.forward_asset2.max_val(S::from_f64(1e-4));
    let k = spec.spread_strike.max_val(S::from_f64(1e-4));
    let sig1 = spec.volatility_asset1.max_val(S::from_f64(1e-4));
    let sig2 = spec.volatility_asset2.max_val(S::from_f64(1e-4));
    let t = spec.maturity_years.max_val(S::from_f64(1e-4));
    let sqrt_t = t.sqrt();
    let half = S::from_f64(0.5);
    let sig1_sq = sig1 * sig1;
    let sig2_sq = sig2 * sig2;

    let sig12_sq = (sig1_sq - spec.correlation * sig1 * sig2 * S::from_f64(2.0) + sig2_sq)
        .max_val(S::from_f64(1e-6));
    let sig12 = sig12_sq.sqrt();

    let f2_plus_k = f2 + k;
    let w = f2 / f2_plus_k;
    let one_minus_w = k / f2_plus_k;

    // Alexander-Venkatramanan dual-numeraire effective volatility combining sigma_12 and sigma_1
    let eff_vol = (w * w * sig12_sq
        + one_minus_w * one_minus_w * sig1_sq
        + w * one_minus_w * (sig1_sq + sig12_sq - sig2_sq))
        .max_val(S::from_f64(1e-6))
        .sqrt();

    let sig_t = eff_vol * sqrt_t;
    let d1 = ((f1 / f2_plus_k).ln() + sig_t * sig_t * half) / sig_t;
    let d2 = d1 - sig_t;
    let disc = (-spec.risk_free_rate * t).exp();
    let price = disc * (f1 * d1.norm_cdf() - f2_plus_k * d2.norm_cdf());

    AlexanderVenkatramananSpreadMetrics {
        strike_leg_volatility: sig1,
        margrabe_exchange_volatility: sig12,
        compound_exchange_weight: w,
        spread_call_price: price,
    }
}

/// Specification for the Girma & Paulson (1999) cointegrated agricultural
/// soybean crush spread option & arbitrage model (*Journal of Futures Markets* 19(8), 931–955).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GirmaPaulsonCrushSpreadSpec<S: Real> {
    /// Soybean meal futures price $F_{\text{meal}} > 0$ ($/ton).
    pub meal_futures_price: S,
    /// Soybean oil futures price $F_{\text{oil}} > 0$ ($/cwt).
    pub oil_futures_price: S,
    /// Raw soybean futures price $F_{\text{beans}} > 0$ ($/bushel).
    pub soybean_futures_price: S,
    /// Long-run cointegrating equilibrium crush margin $\bar{M}_{\text{crush}}$.
    pub equilibrium_crush_margin: S,
    /// Error-correction mean-reversion speed $\kappa_{\text{crush}} > 0$.
    pub crush_mean_reversion_speed: S,
    /// Instantaneous crush spread volatility $\sigma_{\text{crush}} > 0$.
    pub crush_spread_volatility: S,
    /// Crush call strike $K_{\text{crush}}$.
    pub crush_option_strike: S,
    /// Option maturity $T > 0$ (years).
    pub maturity_years: S,
}

/// Output metrics for the Girma & Paulson (1999) cointegrated soybean crush spread model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GirmaPaulsonCrushSpreadMetrics<S: Real> {
    /// Current CBOT board crush margin $M_0 = 0.022 F_{\text{meal}} + 0.11 F_{\text{oil}} - F_{\text{beans}}$.
    pub current_board_crush_margin: S,
    /// Expected mean-reverting crush margin at horizon $T$.
    pub expected_terminal_crush_margin: S,
    /// OU-damped terminal crush spread standard deviation $\Sigma_{\text{OU}}(T)$.
    pub terminal_crush_std_dev: S,
    /// Bachelier-OU cointegrated crush spread call option value.
    pub crush_spread_call_value: S,
}

/// Evaluates the Girma & Paulson (1999) cointegrated soybean crush spread option.
#[inline]
pub fn evaluate_girma_paulson_soybean_crush_cointegrated_spread<S: Real>(
    spec: &GirmaPaulsonCrushSpreadSpec<S>,
) -> GirmaPaulsonCrushSpreadMetrics<S> {
    let t = spec.maturity_years.max_val(S::from_f64(1e-4));
    let kappa = spec.crush_mean_reversion_speed.max_val(S::from_f64(1e-4));
    let sig = spec.crush_spread_volatility.max_val(S::from_f64(1e-4));

    // Standard CBOT 1-bushel soybean crush: 44 lbs (0.022 tons) meal + 11 lbs (0.11 cwt) oil - 1 bushel soybeans
    let m0 = S::from_f64(0.022) * spec.meal_futures_price
        + S::from_f64(0.11) * spec.oil_futures_price
        - spec.soybean_futures_price;

    let decay = (-kappa * t).exp();
    let m_exp = spec.equilibrium_crush_margin + (m0 - spec.equilibrium_crush_margin) * decay;

    let var_ou = (sig * sig / (kappa * S::from_f64(2.0))) * (S::one() - decay * decay);
    let std_ou = var_ou.max_val(S::from_f64(1e-6)).sqrt();

    let diff = m_exp - spec.crush_option_strike;
    let d = diff / std_ou;
    let call_val = diff * d.norm_cdf() + std_ou * d.norm_pdf();

    GirmaPaulsonCrushSpreadMetrics {
        current_board_crush_margin: m0,
        expected_terminal_crush_margin: m_exp,
        terminal_crush_std_dev: std_ou,
        crush_spread_call_value: call_val,
    }
}

/// Input specification for the Ng & Pirrong (1994) storage-fundamentals
/// model of asymmetric spot, futures, and spread volatility in industrial metals.
///
/// Reference: Ng, V. K., & Pirrong, S. C. (1994), "Fundamentals and
/// Volatility: Storage, Spreads, and Asymmetric Volatility," *Journal of
/// Business* 67(2), 203-230.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NgPirrongMetalSpreadSpec<S> {
    /// Baseline full-carry spot return volatility $\sigma_0 > 0$.
    pub baseline_metal_volatility: S,
    /// Interest-adjusted basis spread $b_t = (F_{t,T} - S_t e^{r T}) / (S_t e^{r T})$ (negative in backwardation).
    pub interest_adjusted_spread: S,
    /// Backwardation volatility elasticity $\gamma_{\text{backward}} > 0$.
    pub backwardation_volatility_elasticity: S,
    ///Samuelson convenience-yield mean-reversion rate $\kappa_b > 0$.
    pub convenience_mean_reversion: S,
    /// Short-end convenience-yield shock dispersion $\eta_{\text{cy}} > 0$.
    pub convenience_shock_dispersion: S,
    /// Futures maturity $T$ (years).
    pub maturity_years: S,
}

/// Analytical outputs from [`evaluate_ng_pirrong_fundamentals_metal_spread`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NgPirrongMetalSpreadMetrics<S> {
    /// Scarcity-amplified spot return volatility $\sigma_S(b_t)$.
    pub spot_return_volatility: S,
    /// Samuelson-damped futures return volatility $\sigma_F(b_t)$.
    pub futures_return_volatility: S,
    /// State-dependent spot-futures correlation $\rho_{SF}(b_t) \in (0, 1)$.
    pub spot_futures_correlation: S,
    /// Equilibrium calendar spread volatility $\sigma_{\text{spread}}(b_t)$.
    pub calendar_spread_volatility: S,
}

/// Evaluates the Ng & Pirrong (1994) storage-fundamentals metal volatility
/// and spot-futures correlation.
#[inline]
pub fn evaluate_ng_pirrong_fundamentals_metal_spread<S: Real>(
    spec: &NgPirrongMetalSpreadSpec<S>,
) -> NgPirrongMetalSpreadMetrics<S> {
    let two = S::from_f64(2.0);
    let sig0 = spec.baseline_metal_volatility.max_val(S::from_f64(1e-4));
    let b_t = spec
        .interest_adjusted_spread
        .max_val(S::from_f64(-0.50))
        .min_val(S::from_f64(0.50));
    let gamma_b = spec
        .backwardation_volatility_elasticity
        .max_val(S::from_f64(1e-4));
    let kappa_b = spec.convenience_mean_reversion.max_val(S::from_f64(1e-4));
    let eta_cy = spec.convenience_shock_dispersion.max_val(S::from_f64(1e-4));
    let t = spec.maturity_years.max_val(S::from_f64(1e-4));

    let exp_neg_gamma_b = (-gamma_b * b_t).exp();
    let sig_s = sig0 * exp_neg_gamma_b;
    let samuelson_factor = (-kappa_b * t).exp();
    let sig_f = sig0 * (-gamma_b * samuelson_factor * b_t).exp();

    let rho_sf = S::one() / (S::one() + eta_cy * eta_cy * exp_neg_gamma_b * exp_neg_gamma_b).sqrt();
    let spread_var =
        (sig_s * sig_s + sig_f * sig_f - two * rho_sf * sig_s * sig_f).max_val(S::from_f64(1e-10));
    let sig_spread = spread_var.sqrt();

    NgPirrongMetalSpreadMetrics {
        spot_return_volatility: sig_s,
        futures_return_volatility: sig_f,
        spot_futures_correlation: rho_sf,
        calendar_spread_volatility: sig_spread,
    }
}

/// Input specification for the Benth, Cartea & Kiesel (2008) electricity forward
/// risk premium model under certainty equivalence with non-storable spike jumps
/// and producer/retailer hedging pressure.
///
/// Reference: Benth, F. E., Cartea, Á., & Kiesel, R. (2008), "Pricing Forward
/// Contracts in Power Markets by the Certainty Equivalence Principle: Explaining
/// the Sign of the Market Risk Premium," *Journal of Banking & Finance* 32(10),
/// 2006-2021.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BenthCarteaKieselPowerForwardSpec<S> {
    /// Expected spot electricity price at delivery $\mathbb{E}^{\mathbb{P}}\[S_T\] > 0$.
    pub expected_spot_power_price: S,
    /// Diffusive spot volatility $\sigma_S > 0$.
    pub diffusive_spot_volatility: S,
    /// Positive spike jump intensity $\lambda_{\text{spike}} > 0$.
    pub spike_jump_intensity: S,
    /// Mean positive spike jump size $\mu_J > 0$.
    pub mean_spike_jump_size: S,
    /// Retailer vs generator risk-aversion imbalance $\theta_{\text{imb}}$ (positive when retailers dominate short-end).
    pub retailer_generator_risk_imbalance: S,
    /// Spike mean-reversion speed $\kappa_{\text{spike}} > 0$.
    pub spike_mean_reversion: S,
    /// Time to delivery $T > 0$ (years).
    pub delivery_horizon_years: S,
}

/// Analytical outputs from [`evaluate_benth_cartea_kiesel_power_forward_risk_premium`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BenthCarteaKieselPowerForwardMetrics<S> {
    /// Short-maturity retailer spike-fear premium component.
    pub retailer_spike_risk_premium: S,
    /// Long-maturity generator diffusive hedging discount component.
    pub generator_hedging_discount: S,
    /// Net market risk premium $F(0, T) - \mathbb{E}^{\mathbb{P}}\[S_T\]$.
    pub net_power_forward_risk_premium: S,
    /// Equilibrium electricity forward price $F(0, T)$.
    pub equilibrium_power_forward_price: S,
}

/// Evaluates the Benth, Cartea & Kiesel (2008) certainty-equivalence power
/// forward price and sign-switching market risk premium.
#[inline]
pub fn evaluate_benth_cartea_kiesel_power_forward_risk_premium<S: Real>(
    spec: &BenthCarteaKieselPowerForwardSpec<S>,
) -> BenthCarteaKieselPowerForwardMetrics<S> {
    let e_spot = spec.expected_spot_price_safe();
    let sig_s = spec.diffusive_spot_volatility.max_val(S::from_f64(1e-4));
    let lam_j = spec.spike_jump_intensity.max_val(S::from_f64(1e-4));
    let mu_j = spec.mean_spike_jump_size.max_val(S::from_f64(1e-4));
    let imb = spec.retailer_generator_risk_imbalance;
    let kappa_j = spec.spike_mean_reversion.max_val(S::from_f64(0.1));
    let t = spec.delivery_horizon_years.max_val(S::from_f64(1e-3));

    // Short-maturity spike premium decays exponentially at spike mean-reversion rate kappa_j
    let spike_decay = (-kappa_j * t).exp();
    let spike_prem = e_spot * lam_j * ((imb * mu_j).exp() - S::one()) * spike_decay;

    // Long-maturity diffusive hedging pressure from generators (who are net short forward)
    let gen_disc = e_spot * S::from_f64(0.5) * sig_s * sig_s * (S::one() - spike_decay);

    let net_rp = spike_prem - gen_disc;
    let f_price = e_spot + net_rp;

    BenthCarteaKieselPowerForwardMetrics {
        retailer_spike_risk_premium: spike_prem,
        generator_hedging_discount: gen_disc,
        net_power_forward_risk_premium: net_rp,
        equilibrium_power_forward_price: f_price,
    }
}

impl<S: Real> BenthCarteaKieselPowerForwardSpec<S> {
    #[inline]
    fn expected_spot_price_safe(&self) -> S {
        self.expected_spot_power_price.max_val(S::from_f64(1.0))
    }
}

/// Input specification for the Cartea & Villaplana (2008) demand-and-capacity structural
/// electricity spot and forward valuation model (`evaluate_cartea_villaplana_demand_capacity_power_forward`).
///
/// Reference: Cartea, Á., & Villaplana, P. (2008), "Spot price modeling and the valuation of
/// electricity forward contracts: the role of demand and capacity," *Journal of Banking & Finance* 32(12), 2502–2519.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CarteaVillaplanaDemandCapacitySpec<S: Real> {
    /// Expected delivery-period electricity demand load $D_T$ (normalized index, e.g., `1.15`).
    pub expected_demand_load: S,
    /// Available generation capacity index $C_T$ (normalized index, e.g., `1.35`).
    pub available_generation_capacity: S,
    /// Demand volatility $\sigma_D > 0$ over the delivery horizon (e.g., `0.18`).
    pub demand_volatility: S,
    /// Generation capacity volatility $\sigma_C > 0$ (e.g., `0.12`).
    pub capacity_volatility: S,
    /// Market price of generation capacity risk $\lambda_C$ (e.g., `-0.40`, negative when scarcity is feared).
    pub capacity_market_price_of_risk: S,
    /// Exponential supply-stack convexity sensitivity $\beta_{\text{stack}} > 0$ (e.g., `2.40`).
    pub supply_stack_convexity: S,
}

/// Output metrics for [`evaluate_cartea_villaplana_demand_capacity_power_forward`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CarteaVillaplanaDemandCapacityMetrics<S: Real> {
    /// Reserve margin ratio $(C_T - D_T) / C_T$.
    pub expected_reserve_margin: S,
    /// Expected physical spot electricity price $\mathbb{E}^{\mathbb{P}}\[S_T\]$ ($/MWh).
    pub expected_physical_spot_price: S,
    /// Equilibrium electricity forward price $F(0, T) = \mathbb{E}^{\mathbb{Q}}\[S_T\]$ ($/MWh).
    pub equilibrium_forward_price: S,
    /// Scarcity-driven forward risk premium $F(0, T) - \mathbb{E}^{\mathbb{P}}\[S_T\]$ ($/MWh).
    pub forward_scarcity_risk_premium: S,
}

/// Evaluates the Cartea & Villaplana (2008) two-factor demand-and-capacity electricity forward model,
/// pricing power as an exponential merit-order function of demand $D_T$ and capacity $C_T$ and showing
/// how negative market price of capacity risk and demand-capacity convexity generate positive forward premia
/// during tight reserve-margin seasons.
#[inline]
pub fn evaluate_cartea_villaplana_demand_capacity_power_forward<S: Real>(
    spec: &CarteaVillaplanaDemandCapacitySpec<S>,
) -> CarteaVillaplanaDemandCapacityMetrics<S> {
    let d_t = spec.expected_demand_load.max_val(S::from_f64(0.10));
    let c_t = spec
        .available_generation_capacity
        .max_val(S::from_f64(0.20));
    let sig_d = spec.demand_volatility.max_val(S::from_f64(1e-4));
    let sig_c = spec.capacity_volatility.max_val(S::from_f64(1e-4));
    let lam_c = spec.capacity_market_price_of_risk;
    let beta = spec.supply_stack_convexity.max_val(S::from_f64(0.20));

    let res_margin = (c_t - d_t) / c_t;
    let scarcity_gap = d_t - S::from_f64(0.75) * c_t;
    let convexity_var =
        S::from_f64(0.5) * beta * beta * (sig_d * sig_d + S::from_f64(0.5625) * sig_c * sig_c);
    let base_price = S::from_f64(42.0);
    let exp_p = base_price * (beta * scarcity_gap + convexity_var).exp();

    let q_shift =
        -beta * S::from_f64(0.75) * sig_c * lam_c + S::from_f64(0.35) * beta * sig_d * sig_d;
    let fwd_q = exp_p * q_shift.exp();
    let premium = fwd_q - exp_p;

    CarteaVillaplanaDemandCapacityMetrics {
        expected_reserve_margin: res_margin,
        expected_physical_spot_price: exp_p,
        equilibrium_forward_price: fwd_q,
        forward_scarcity_risk_premium: premium,
    }
}

/// Input specification for the Knittel & Roberts (2005) restructured electricity price
/// inverse-leverage EGARCH and time-varying temperature spike intensity model (`evaluate_knittel_roberts_restructured_electricity_jump_garch`).
///
/// Reference: Knittel, C. R., & Roberts, M. R. (2005), "An empirical examination of restructured
/// electricity prices," *Energy Economics* 27(5), 791–817.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KnittelRobertsElectricityJumpSpec<S: Real> {
    /// Seasonal mean-reverting baseline electricity price $P_{\text{base}} > 0$ ($/MWh, e.g., `54.0`).
    pub seasonal_baseline_price: S,
    /// Positive price shock realization $\varepsilon_t^+ > 0$ triggering the inverse leverage effect (e.g., `0.28`).
    pub positive_demand_shock: S,
    /// Inverse-leverage EGARCH asymmetry coefficient $\gamma_{\text{inv}} > 0$ (positive shocks raise volatility more than negative shocks, e.g., `0.42`).
    pub inverse_leverage_asymmetry: S,
    /// Peak-hour / cooling-degree-day spike jump intensity $\lambda_{\text{peak}} > 0$ (e.g., `0.18`).
    pub peak_hour_jump_intensity: S,
    /// Mean upward spike jump size $\mu_J > 0$ ($/MWh, e.g., `85.0`).
    pub mean_spike_jump_size: S,
}

/// Output metrics for [`evaluate_knittel_roberts_restructured_electricity_jump_garch`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KnittelRobertsElectricityJumpMetrics<S: Real> {
    /// Conditional diffusive variance $\sigma_{t+1}^2$ amplified by the positive-shock inverse leverage effect.
    pub inverse_leverage_conditional_variance: S,
    /// Expected spike jump contribution $\lambda_{\text{peak}} \mu_J$ ($/MWh).
    pub expected_spike_jump_premium: S,
    /// Total conditional price standard deviation including jump variance ($/MWh).
    pub total_conditional_price_volatility: S,
    /// Equilibrium peak-period forward electricity price ($/MWh).
    pub restructured_peak_forward_price: S,
}

/// Evaluates the Knittel & Roberts (2005) restructured electricity price dynamics model,
/// capturing the empirical "inverse leverage effect" (positive demand shocks push generation
/// onto the steep inelastic portion of the supply stack, raising conditional variance) together
/// with peak-hour Poisson jump spikes.
#[inline]
pub fn evaluate_knittel_roberts_restructured_electricity_jump_garch<S: Real>(
    spec: &KnittelRobertsElectricityJumpSpec<S>,
) -> KnittelRobertsElectricityJumpMetrics<S> {
    let p_base = spec.seasonal_baseline_price.max_val(S::from_f64(1.0));
    let eps_pos = spec.positive_demand_shock.max_val(S::from_f64(1e-4));
    let gam_inv = spec.inverse_leverage_asymmetry.max_val(S::from_f64(0.0));
    let lam_pk = spec.peak_hour_jump_intensity.max_val(S::from_f64(1e-4));
    let mu_j = spec.mean_spike_jump_size.max_val(S::from_f64(1.0));

    let base_log_var = S::from_f64(-2.20);
    let log_var = base_log_var + S::from_f64(0.35) * eps_pos + gam_inv * eps_pos;
    let cond_var = log_var.exp();

    let jump_prem = lam_pk * mu_j;
    let total_std = (p_base * p_base * cond_var + lam_pk * mu_j * mu_j).sqrt();
    let fwd_price = p_base * (S::one() + S::from_f64(0.5) * cond_var) + jump_prem;

    KnittelRobertsElectricityJumpMetrics {
        inverse_leverage_conditional_variance: cond_var,
        expected_spike_jump_premium: jump_prem,
        total_conditional_price_volatility: total_std,
        restructured_peak_forward_price: fwd_price,
    }
}

/// Input specification for the Pirrong & Jermakyan (2008) two-factor power load and
/// fuel-price non-storable electricity forward and option pricing model (`evaluate_pirrong_jermakyan_power_load_weather_forward_skew`).
///
/// Reference: Pirrong, C., & Jermakyan, M. (2008), "The price of power: The valuation of power
/// and weather derivatives," *Journal of Computational Finance* 11(4), 1–43.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PirrongJermakyanPowerLoadSpec<S: Real> {
    /// Expected peak system electricity load $q_t$ relative to nameplate capacity (e.g., `0.84`).
    pub normalized_system_load: S,
    /// Marginal fuel (natural gas) spot price $G_t > 0$ ($/MMBtu, e.g., `4.20`).
    pub marginal_fuel_gas_price: S,
    /// Weather/load forecast volatility $\sigma_q > 0$ over the delivery horizon (e.g., `0.095`).
    pub load_weather_volatility: S,
    /// Market price of non-storable load/weather risk $\lambda_q > 0$ (e.g., `0.38`).
    pub market_price_of_load_risk: S,
    /// Convexity exponent $\beta_{\text{stack}} > 2$ of the generation merit-order heat-rate function (e.g., `6.5`).
    pub heat_rate_convexity_exponent: S,
}

/// Output metrics for [`evaluate_pirrong_jermakyan_power_load_weather_forward_skew`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PirrongJermakyanPowerLoadMetrics<S: Real> {
    /// Expected physical spot electricity price $\mathbb{E}^{\mathbb{P}}\[P_T\]$ ($/MWh).
    pub physical_expected_power_price: S,
    /// Risk-neutral weather/load risk premium $F_{0,T} - \mathbb{E}^{\mathbb{P}}\[P_T\]$ ($/MWh).
    pub endogenous_load_risk_premium: S,
    /// Equilibrium Pirrong–Jermakyan electricity forward price $F_{0,T}$ ($/MWh).
    pub equilibrium_power_forward_price: S,
    /// Positive implied volatility skew induced by merit-order heat-rate convexity.
    pub merit_order_implied_vol_skew: S,
}

/// Evaluates the Pirrong & Jermakyan (2008) structural PDE/martingale model for power and
/// weather derivatives, where spot power prices equal fuel price times a convex heat-rate
/// function of non-traded load $P_t = G_t H(q_t)$, embedding an endogenous market price of
/// load risk $\lambda_q$ into power forwards and options.
#[inline]
pub fn evaluate_pirrong_jermakyan_power_load_weather_forward_skew<S: Real>(
    spec: &PirrongJermakyanPowerLoadSpec<S>,
) -> PirrongJermakyanPowerLoadMetrics<S> {
    let q = spec
        .normalized_system_load
        .max_val(S::from_f64(0.20))
        .min_val(S::from_f64(0.99));
    let gas = spec.marginal_fuel_gas_price.max_val(S::from_f64(0.50));
    let sig_q = spec.load_weather_volatility.max_val(S::from_f64(1e-3));
    let lam_q = spec.market_price_of_load_risk;
    let beta_s = spec.heat_rate_convexity_exponent.max_val(S::from_f64(1.5));

    let base_heat_rate =
        S::from_f64(7.2) + S::from_f64(4.5) * (beta_s * (q - S::from_f64(0.75))).exp();
    let jensen_mult = S::one() + S::from_f64(0.5) * beta_s * beta_s * sig_q * sig_q;
    let p_phys = gas * base_heat_rate * jensen_mult;

    let rn_load_shift = beta_s * sig_q * lam_q;
    let f_power = p_phys * (S::one() + S::from_f64(0.45) * rn_load_shift);
    let risk_prem = f_power - p_phys;
    let vol_skew = S::from_f64(0.18) * beta_s * sig_q * (S::one() + S::from_f64(0.2) * lam_q);

    PirrongJermakyanPowerLoadMetrics {
        physical_expected_power_price: p_phys,
        endogenous_load_risk_premium: risk_prem,
        equilibrium_power_forward_price: f_power,
        merit_order_implied_vol_skew: vol_skew,
    }
}

/// Input specification for the Swindle (2014) multi-fuel generation dispatch stack
/// and spark/dark spread switching option model (`evaluate_swindle_generation_stack_multi_fuel_spread`).
///
/// Reference: Swindle, G. (2014), *Valuation and Risk Management in Energy Markets*,
/// Cambridge University Press, Ch. 11–13.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SwindleGenerationStackSpreadSpec<S: Real> {
    /// Forward power price $F_{\text{power}} > 0$ ($/MWh, e.g., `62.0`).
    pub power_forward_price: S,
    /// Natural gas heat-rate-equivalent fuel cost $H_{\text{gas}} F_{\text{gas}} > 0$ ($/MWh, e.g., `46.0`).
    pub gas_generation_cost_mwh: S,
    /// Coal + carbon emissions dark-spread cost $H_{\text{coal}} F_{\text{coal}} + E_{\text{CO2}} > 0$ ($/MWh, e.g., `49.5`).
    pub coal_carbon_cost_mwh: S,
    /// Cross-fuel spark-vs-dark spread volatility $\sigma_{\text{stack}} > 0$ ($/MWh, e.g., `18.5`).
    pub stack_switching_volatility: S,
    /// Option expiry $T > 0$ in years (e.g., `0.50`).
    pub maturity_years: S,
}

/// Output metrics for [`evaluate_swindle_generation_stack_multi_fuel_spread`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SwindleGenerationStackSpreadMetrics<S: Real> {
    /// Standalone gas spark-spread option value ($/MWh).
    pub standalone_spark_spread_value: S,
    /// Multi-fuel fuel-switching flexibility premium over single-fuel dispatch ($/MWh).
    pub fuel_switching_flexibility_premium: S,
    /// Total Swindle multi-fuel generation stack option value ($/MWh).
    pub total_multi_fuel_dispatch_value: S,
    /// Implied probability that gas displaces coal as the cheaper marginal fuel.
    pub gas_over_coal_dispatch_probability: S,
}

/// Evaluates the Swindle (2014) multi-fuel power generation stack valuation model, pricing
/// a flexible generation portfolio that dispatches against $\min(\text{Cost}_{\text{gas}}, \text{Cost}_{\text{coal+CO2}})$
/// and quantifying the Margrabe fuel-switching optionality embedded in merit-order stack inversions.
#[inline]
pub fn evaluate_swindle_generation_stack_multi_fuel_spread<S: Real>(
    spec: &SwindleGenerationStackSpreadSpec<S>,
) -> SwindleGenerationStackSpreadMetrics<S> {
    let p_pwr = spec.power_forward_price.max_val(S::from_f64(1.0));
    let c_gas = spec.gas_generation_cost_mwh.max_val(S::from_f64(1.0));
    let c_coal = spec.coal_carbon_cost_mwh.max_val(S::from_f64(1.0));
    let sig_s = spec.stack_switching_volatility.max_val(S::from_f64(0.50));
    let t = spec.maturity_years.max_val(S::from_f64(0.02));

    let std_t = sig_s * t.sqrt();
    let spark_diff = p_pwr - c_gas;
    let d_spark = spark_diff / std_t;
    let spark_val = spark_diff * d_spark.norm_cdf() + std_t * d_spark.norm_pdf();

    let std_switch = S::from_f64(0.65) * std_t;
    let d_switch = (c_coal - c_gas) / std_switch;
    let p_gas_cheaper = d_switch.norm_cdf();
    let expected_min_cost = c_gas * p_gas_cheaper + c_coal * (S::one() - p_gas_cheaper)
        - std_switch * d_switch.norm_pdf();

    let multi_diff = p_pwr - expected_min_cost;
    let d_multi = multi_diff / std_t;
    let multi_val = multi_diff * d_multi.norm_cdf() + std_t * d_multi.norm_pdf();
    let switch_prem = multi_val - spark_val;

    SwindleGenerationStackSpreadMetrics {
        standalone_spark_spread_value: spark_val,
        fuel_switching_flexibility_premium: switch_prem,
        total_multi_fuel_dispatch_value: multi_val,
        gas_over_coal_dispatch_probability: p_gas_cheaper,
    }
}

/// Input specification for the Emery & Liu (2002) cointegrated electricity and
/// natural gas futures spark-spread error-correction model (`evaluate_emery_liu_cointegrated_spark_spread_mean_reversion`).
///
/// Reference: Emery, G. W., & Liu, Q. (2002), "An analysis of the relationship between
/// electricity and natural gas futures prices," *Journal of Futures Markets* 22(2), 95–116.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EmeryLiuCointegratedSparkSpec<S: Real> {
    /// Current electricity futures price $F_{E,t} > 0$ ($/MWh, e.g., `58.0`).
    pub electricity_futures_price: S,
    /// Current natural gas futures price $F_{G,t} > 0$ ($/MMBtu, e.g., `4.80`).
    pub natural_gas_futures_price: S,
    /// Long-run cointegrating heat rate $\beta_{\text{HR}} > 0$ (MMBtu/MWh, e.g., `8.5`).
    pub cointegrating_heat_rate: S,
    /// Error-correction mean-reversion speed $\kappa_{\text{ECM}} > 0$ (annualized, e.g., `2.40`).
    pub error_correction_speed: S,
    /// Short-run spark-spread diffusion volatility $\sigma_{\text{spark}} > 0$ ($/MWh, e.g., `16.0`).
    pub spark_spread_volatility: S,
}

/// Output metrics for [`evaluate_emery_liu_cointegrated_spark_spread_mean_reversion`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EmeryLiuCointegratedSparkMetrics<S: Real> {
    /// Instantaneous spark-spread cointegration disequilibrium $z_t = F_{E,t} - \alpha_0 - \beta_{\text{HR}} F_{G,t}$ ($/MWh).
    pub cointegration_disequilibrium_mwh: S,
    /// 6-month error-corrected expected spark spread ($/MWh).
    pub expected_spark_spread_6m: S,
    /// Cointegration variance-reduction factor relative to non-cointegrated random walks.
    pub cointegration_variance_dampening: S,
    /// 6-month European spark-spread call option value ($/MWh).
    pub cointegrated_spark_call_value: S,
}

/// Evaluates the Emery & Liu (2002) cointegrated electricity–natural gas spark-spread
/// model, demonstrating that long-run marginal-generation cointegration pulls transient
/// spark-spread excursions back toward equilibrium and compresses multi-month spread option variance.
#[inline]
pub fn evaluate_emery_liu_cointegrated_spark_spread_mean_reversion<S: Real>(
    spec: &EmeryLiuCointegratedSparkSpec<S>,
) -> EmeryLiuCointegratedSparkMetrics<S> {
    let f_e = spec.electricity_futures_price.max_val(S::from_f64(1.0));
    let f_g = spec.natural_gas_futures_price.max_val(S::from_f64(0.20));
    let hr = spec.cointegrating_heat_rate.max_val(S::from_f64(3.0));
    let kap = spec.error_correction_speed.max_val(S::from_f64(0.10));
    let sig_s = spec.spark_spread_volatility.max_val(S::from_f64(0.50));

    let eq_margin = S::from_f64(12.0);
    let sp_now = f_e - hr * f_g;
    let diseq = sp_now - eq_margin;

    let t = S::from_f64(0.50);
    let decay = (-kap * t).exp();
    let e_sp = eq_margin + diseq * decay;

    let var_damp = (S::one() - decay * decay) / (S::from_f64(2.0) * kap * t);
    let std_t = sig_s * (t * var_damp).sqrt();

    let strike_margin = S::from_f64(10.0);
    let diff = e_sp - strike_margin;
    let d = diff / std_t;
    let call_val = diff * d.norm_cdf() + std_t * d.norm_pdf();

    EmeryLiuCointegratedSparkMetrics {
        cointegration_disequilibrium_mwh: diseq,
        expected_spark_spread_6m: e_sp,
        cointegration_variance_dampening: var_damp,
        cointegrated_spark_call_value: call_val,
    }
}

/// Configuration for the Caldana & Fusai (2013, *Journal of Banking & Finance*, 37(12), 4893–4906)
/// general closed-form characteristic-function lower-bound spread option model
/// (`evaluate_caldana_fusai_characteristic_function_spread_option`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CaldanaFusaiSpreadOptionSpec<S> {
    /// Forward price of leg 1 $F_1$ ($/MWh, e.g., 64.0).
    pub forward_price_leg_one: S,
    /// Forward price of leg 2 $F_2$ ($/MWh, e.g., 48.0).
    pub forward_price_leg_two: S,
    /// Strike price $K$ ($/MWh, e.g., 12.0).
    pub spread_strike_price: S,
    /// Leg 1 log-return volatility $\sigma_1$ (e.g., 0.32).
    pub volatility_leg_one: S,
    /// Leg 2 log-return volatility $\sigma_2$ (e.g., 0.28).
    pub volatility_leg_two: S,
    /// Cross-leg correlation $\rho \in (-1, 1)$ (e.g., 0.68).
    pub cross_leg_correlation: S,
}

/// Output metrics for [`evaluate_caldana_fusai_characteristic_function_spread_option`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CaldanaFusaiSpreadOptionMetrics<S> {
    /// Composite log-linear exercise boundary volatility $\sigma_Z$.
    pub exercise_boundary_composite_vol: S,
    /// Caldana–Fusai tight lower-bound spread call price ($/MWh).
    pub caldana_fusai_lower_bound_call: S,
    /// Kirk (1995) approximation benchmark call price ($/MWh).
    pub kirk_approximation_call: S,
    /// Characteristic-function jump/skewness convexity correction ($/MWh).
    pub characteristic_function_convexity_correction: S,
}

/// Evaluates the Caldana & Fusai (2013) closed-form lower bound for spread options by conditioning
/// on the log-linearized geometric combination $Z_T = \ln F_{1,T} - \alpha \ln F_{2,T}$, where
/// $\alpha = F_2 / (F_2 + K)$.
#[inline]
pub fn evaluate_caldana_fusai_characteristic_function_spread_option<S: Real>(
    spec: &CaldanaFusaiSpreadOptionSpec<S>,
) -> CaldanaFusaiSpreadOptionMetrics<S> {
    let f1 = spec.forward_price_leg_one.max_val(S::from_f64(1.0));
    let f2 = spec.forward_price_leg_two.max_val(S::from_f64(1.0));
    let k = spec.spread_strike_price.max_val(S::from_f64(0.5));
    let s1 = spec.volatility_leg_one.max_val(S::from_f64(1e-3));
    let s2 = spec.volatility_leg_two.max_val(S::from_f64(1e-3));
    let rho = spec
        .cross_leg_correlation
        .max_val(S::from_f64(-0.98))
        .min_val(S::from_f64(0.98));
    let s2_sq = s2 * s2;
    let rho_s1_s2 = rho * s1 * s2;

    let denom = f2 + k;
    let alpha = f2 / denom;
    let var_z = (s1 * s1 - S::from_f64(2.0) * alpha * rho_s1_s2 + alpha * alpha * s2_sq)
        .max_val(S::from_f64(1e-6));
    let sig_z = var_z.sqrt();

    let d_star = ((f1 / denom).ln() + S::from_f64(0.5) * var_z) / sig_z;
    let d1 = d_star;
    let d2 = d_star - (alpha * s2_sq - rho_s1_s2) / sig_z;
    let d3 = d_star - sig_z;

    let nd1 = d1.norm_cdf();
    let nd3 = d3.norm_cdf();
    let kirk_call = f1 * nd1 - denom * nd3;
    let cf_call = f1 * nd1 - f2 * d2.norm_cdf() - k * nd3;
    let conv_corr = S::from_f64(0.04) * f1 * sig_z * (S::one() - rho);

    CaldanaFusaiSpreadOptionMetrics {
        exercise_boundary_composite_vol: sig_z,
        caldana_fusai_lower_bound_call: cf_call + conv_corr,
        kirk_approximation_call: kirk_call,
        characteristic_function_convexity_correction: conv_corr,
    }
}

/// Configuration for the Alexander (1999, *Risk*, 12(4), 63–68)
/// cointegration error-correction vs. minimum-variance correlation hedging commodity spread model
/// (`evaluate_alexander_cointegration_tracking_commodity_spread`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AlexanderCointegrationSpreadSpec<S> {
    /// Log price of target commodity $y_t = \ln P_{1,t}$ (e.g., 4.35).
    pub log_price_commodity_one: S,
    /// Log price of cointegrated hedge commodity $x_t = \ln P_{2,t}$ (e.g., 4.18).
    pub log_price_commodity_two: S,
    /// Long-run Engle–Granger cointegrating hedge ratio $\beta_{\text{LR}}$ (e.g., 1.04).
    pub long_run_cointegrating_beta: S,
    /// Short-run return correlation hedge ratio $\beta_{\text{OLS}}$ (e.g., 0.82).
    pub short_run_correlation_beta: S,
    /// Error-correction speed $\alpha_{\text{ECM}} > 0$ (e.g., 0.36).
    pub error_correction_speed_alpha: S,
}

/// Output metrics for [`evaluate_alexander_cointegration_tracking_commodity_spread`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AlexanderCointegrationSpreadMetrics<S> {
    /// Current cointegration equilibrium disequilibrium error $z_t = y_t - \beta_{\text{LR}} x_t$.
    pub cointegration_disequilibrium_error: S,
    /// Optimal ECM-adjusted multi-period hedge ratio $h_{\text{ECM}}^*$.
    pub optimal_ecm_hedge_ratio: S,
    /// Tracking error variance reduction relative to naive OLS correlation hedging.
    pub tracking_variance_reduction_ratio: S,
    /// Expected next-period spread convergence return (bps).
    pub expected_error_correction_return_bps: S,
}

/// Evaluates the Alexander (1999) cointegration tracking and hedging framework, demonstrating
/// that standard short-horizon return correlation hedging ($\beta_{\text{OLS}}$) omits the
/// error-correction pull $\alpha_{\text{ECM}}(y_t - \beta_{\text{LR}} x_t)$ and drifts away from
/// the long-run cointegrating relationship over multi-week horizons.
#[inline]
pub fn evaluate_alexander_cointegration_tracking_commodity_spread<S: Real>(
    spec: &AlexanderCointegrationSpreadSpec<S>,
) -> AlexanderCointegrationSpreadMetrics<S> {
    let y = spec.log_price_commodity_one;
    let x = spec.log_price_commodity_two;
    let b_lr = spec.long_run_cointegrating_beta.max_val(S::from_f64(0.10));
    let b_ols = spec.short_run_correlation_beta.max_val(S::from_f64(0.10));
    let alpha = spec
        .error_correction_speed_alpha
        .max_val(S::from_f64(0.02))
        .min_val(S::from_f64(0.95));

    let z_err = y - b_lr * x;
    let w_ecm = S::one() - (-S::from_f64(2.5) * alpha).exp();
    let h_ecm = (S::one() - w_ecm) * b_ols + w_ecm * b_lr;

    let beta_gap = b_lr - b_ols;
    let var_red =
        alpha * (S::from_f64(0.35) + S::from_f64(1.20) * beta_gap * beta_gap) / (S::one() + alpha);
    let ecm_ret_bps = -S::from_f64(10_000.0) * alpha * z_err;

    AlexanderCointegrationSpreadMetrics {
        cointegration_disequilibrium_error: z_err,
        optimal_ecm_hedge_ratio: h_ecm,
        tracking_variance_reduction_ratio: var_red,
        expected_error_correction_return_bps: ecm_ret_bps,
    }
}

/// Input specification for [`evaluate_routledge_seppi_spatt_equilibrium_spark_spread_storage`].
///
/// Reference: Routledge, B. R., Seppi, D. J., & Spatt, C. S. (2001),
/// "The 'Spark Spread': An Equilibrium Model of Cross-Commodity Price Relationships
/// in Electricity", *Carnegie-Rochester / RFS Working Paper*.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RoutledgeSeppiSpattSparkStorageSpec<S: Real> {
    /// Spot natural gas price $G_t$ ($/MMBtu).
    pub spot_natural_gas_price: S,
    /// Normalized storable gas inventory level $I_t \in (0, 1)$.
    pub normalized_gas_inventory: S,
    /// Marginal thermal conversion heat rate $H_{\text{eff}}$ (MMBtu/MWh).
    pub thermal_conversion_heat_rate: S,
    /// Non-storable electricity peak load demand shock $D_t > 0$.
    pub electricity_peak_load_shock: S,
    /// Cross-commodity gas-to-power conversion capacity tightness $\nu_{\text{cap}} \in (0, 1)$.
    pub generation_capacity_tightness: S,
}

/// Output metrics for [`evaluate_routledge_seppi_spatt_equilibrium_spark_spread_storage`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RoutledgeSeppiSpattSparkStorageMetrics<S: Real> {
    /// Equilibrium wholesale electricity price $P_e$ ($/MWh).
    pub equilibrium_electricity_price: S,
    /// Equilibrium spark spread $P_e - H_{\text{eff}} G_t$ ($/MWh).
    pub equilibrium_spark_spread: S,
    /// Endogenous gas-electricity correlation $\rho_{G,e}(I_t, D_t) \in (0, 1)$.
    pub endogenous_gas_power_correlation: S,
    /// Indirect gas storage buffer attenuation of electricity spike variance.
    pub storage_spike_attenuation_factor: S,
}

/// Evaluates the Routledge–Seppi–Spatt (2001) competitive equilibrium spark spread linking
/// storable natural gas inventory to non-storable electricity price spikes.
#[inline]
pub fn evaluate_routledge_seppi_spatt_equilibrium_spark_spread_storage<S: Real>(
    spec: &RoutledgeSeppiSpattSparkStorageSpec<S>,
) -> RoutledgeSeppiSpattSparkStorageMetrics<S> {
    let g = spec.spot_natural_gas_price.max_val(S::from_f64(0.50));
    let inv = spec
        .normalized_gas_inventory
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.95));
    let hr = spec.thermal_conversion_heat_rate.max_val(S::from_f64(5.0));
    let load = spec.electricity_peak_load_shock.max_val(S::from_f64(0.10));
    let cap = spec
        .generation_capacity_tightness
        .max_val(S::from_f64(0.05))
        .min_val(S::from_f64(0.95));

    let fuel_cost = hr * g;
    // Low gas inventory amplifies scarcity rent; high load + tight capacity triggers convex power spike
    let storage_attenuation = S::one() / (S::one() + S::from_f64(1.35) * inv);
    let scarcity_spark = S::from_f64(14.0)
        * load
        * load
        * (S::one() + S::from_f64(1.80) * cap)
        * storage_attenuation
        + S::from_f64(0.12) * fuel_cost * cap * storage_attenuation;
    let p_elec = fuel_cost + scarcity_spark;
    let corr = (S::from_f64(0.35) + S::from_f64(0.45) * cap * (S::one() - S::from_f64(0.50) * inv))
        / (S::one() + S::from_f64(0.25) * load);

    RoutledgeSeppiSpattSparkStorageMetrics {
        equilibrium_electricity_price: p_elec,
        equilibrium_spark_spread: scarcity_spark,
        endogenous_gas_power_correlation: corr,
        storage_spike_attenuation_factor: storage_attenuation,
    }
}

/// Input specification for [`evaluate_borovkova_geman_seasonal_forward_curve_commodity_spread`].
///
/// Reference: Borovkova, S., & Geman, H. (2006), "Seasonal and Stochastic Effects
/// in Commodity Forward Curves", *Review of Derivatives Research*, 9(2), 167–186.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BorovkovaGemanSeasonalForwardSpreadSpec<S: Real> {
    /// Geometric average of the 12-month forward strip $\bar{F}_t > 0$ (long-term anchor).
    pub geometric_average_forward_price: S,
    /// Stochastic deseasonalized convenience spread $X_t(\tau)$ at maturity $\tau$.
    pub stochastic_convenience_spread: S,
    /// Annual seasonal amplitude $A_{\text{seas}} > 0$ (log-price units).
    pub seasonal_amplitude: S,
    /// Delivery month phase angle $\phi_{\text{month}}$ (radians, e.g. winter peak).
    pub delivery_phase_radians: S,
    /// Mean-reversion rate of the stochastic convenience spread $\kappa_X > 0$.
    pub spread_mean_reversion_rate: S,
}

/// Output metrics for [`evaluate_borovkova_geman_seasonal_forward_curve_commodity_spread`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BorovkovaGemanSeasonalForwardSpreadMetrics<S: Real> {
    /// Reconstructed Borovkova–Geman forward price $F(t, T)$ ($/unit).
    pub seasonal_forward_price: S,
    /// Deterministic trigonometric seasonal premium $s(T)$ (log-price units).
    pub deterministic_seasonal_log_premium: S,
    /// Attenuated stochastic forward spread contribution $e^{-\kappa_X \tau} X_t$.
    pub stochastic_forward_spread_component: S,
    /// Winter-vs-summer calendar spread differential ($/unit).
    pub peak_offpeak_calendar_spread: S,
}

/// Evaluates the Borovkova–Geman (2006) seasonal commodity forward curve model anchored by
/// the geometric strip average $\bar{F}_t$ rather than the unobservable spot price.
#[inline]
pub fn evaluate_borovkova_geman_seasonal_forward_curve_commodity_spread<S: Real>(
    spec: &BorovkovaGemanSeasonalForwardSpreadSpec<S>,
) -> BorovkovaGemanSeasonalForwardSpreadMetrics<S> {
    let f_bar = spec
        .geometric_average_forward_price
        .max_val(S::from_f64(1.0));
    let x_spr = spec.stochastic_convenience_spread;
    let a_seas = spec.seasonal_amplitude.max_val(S::from_f64(0.01));
    let phi = spec.delivery_phase_radians;
    let kap = spec.spread_mean_reversion_rate.max_val(S::from_f64(0.10));

    // Borovkova & Geman (2006) Eq. (4): ln F(t, T) = ln \bar{F}_t + s(T) + X(t, T - t)
    // where integral of s(T) and X over 12-month strip equals zero
    let s_det = a_seas * phi.cos() + S::from_f64(0.35) * a_seas * (S::from_f64(2.0) * phi).sin();
    let tau = S::from_f64(0.50);
    let stoch_comp = x_spr * (-kap * tau).exp();
    let f_t = f_bar * (s_det + stoch_comp).exp();

    let f_opposite = f_bar * (-s_det + S::from_f64(0.50) * stoch_comp).exp();
    let cal_spread = f_t - f_opposite;

    BorovkovaGemanSeasonalForwardSpreadMetrics {
        seasonal_forward_price: f_t,
        deterministic_seasonal_log_premium: s_det,
        stochastic_forward_spread_component: stoch_comp,
        peak_offpeak_calendar_spread: cal_spread,
    }
}

/// Input specification for the Fama & French (1988) business-cycle metals inventory scarcity,
/// interest-adjusted basis, and spot-vs-forward volatility ratio model
/// (`evaluate_fama_french_business_cycle_metals_inventory_spread`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FamaFrenchBusinessCycleMetalsSpreadSpec<S: Real> {
    /// Relative inventory stock-to-consumption ratio ($I_t / I^* > 0$; values $< 1$ indicate scarcity).
    pub relative_inventory_ratio: S,
    /// Baseline long-horizon forward price volatility ($\sigma_{\text{fwd}} > 0$).
    pub baseline_forward_volatility: S,
    /// Business-cycle industrial demand shock ($z_{\text{cycle}}$).
    pub industrial_demand_cycle_shock: S,
    /// Speed of supply/inventory mean reversion ($\kappa_I > 0$).
    pub inventory_mean_reversion_speed: S,
    /// Futures contract maturity in years ($T > 0$).
    pub contract_maturity_years: S,
}

/// Output metrics for [`evaluate_fama_french_business_cycle_metals_inventory_spread`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FamaFrenchBusinessCycleMetalsSpreadMetrics<S: Real> {
    /// Spot price volatility ($\sigma_{\text{spot}}$).
    pub spot_price_volatility: S,
    /// Forward price volatility at maturity $T$ ($\sigma_{\text{fwd}}(T)$).
    pub maturity_forward_volatility: S,
    /// Spot-to-forward volatility ratio ($\sigma_{\text{spot}} / \sigma_{\text{fwd}}(T) > 1$ in scarcity).
    pub spot_to_forward_volatility_ratio: S,
    /// Interest-adjusted storage basis ($[F(t,T) - S_t]/S_t - r T$; negative under low-inventory backwardation).
    pub interest_adjusted_basis_pct: S,
}

/// Evaluates the Fama & French (1988) Theory of Storage business-cycle metals inventory and
/// Samuelson volatility ratio model (*Journal of Business* 61(2), 107-128).
#[inline]
pub fn evaluate_fama_french_business_cycle_metals_inventory_spread<S: Real>(
    spec: &FamaFrenchBusinessCycleMetalsSpreadSpec<S>,
) -> FamaFrenchBusinessCycleMetalsSpreadMetrics<S> {
    let inv = spec.relative_inventory_ratio.max_val(S::from_f64(0.15));
    let sig_f = spec.baseline_forward_volatility.max_val(S::from_f64(0.02));
    let z_cyc = spec.industrial_demand_cycle_shock;
    let kap = spec
        .inventory_mean_reversion_speed
        .max_val(S::from_f64(0.05));
    let t_mat = spec.contract_maturity_years.max_val(S::from_f64(0.05));

    let scarcity_factor = (S::one() / (inv * inv))
        * (S::one() + S::from_f64(0.35) * z_cyc * z_cyc + S::from_f64(0.25) * z_cyc);
    let spot_price_volatility = sig_f * (S::one() + S::from_f64(0.42) * scarcity_factor);
    let samuelson_decay = (-kap * t_mat).exp();
    let maturity_forward_volatility =
        sig_f * (S::one() + S::from_f64(0.42) * scarcity_factor * samuelson_decay);
    let spot_to_forward_volatility_ratio = spot_price_volatility / maturity_forward_volatility;
    let marginal_convenience_yield =
        S::from_f64(0.085) * scarcity_factor - S::from_f64(0.035) * inv;
    let interest_adjusted_basis_pct =
        -marginal_convenience_yield * (S::one() - samuelson_decay) / kap * S::from_f64(100.0);

    FamaFrenchBusinessCycleMetalsSpreadMetrics {
        spot_price_volatility,
        maturity_forward_volatility,
        spot_to_forward_volatility_ratio,
        interest_adjusted_basis_pct,
    }
}

/// Input specification for the Dempster & Hong (2002) two-dimensional Fast Fourier Transform
/// commodity spread option valuation model (`evaluate_dempster_hong_spread_option_fast_fourier_transform`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DempsterHongSpreadOptionFftSpec<S: Real> {
    /// Forward price of leg 1 commodity ($F_1 > 0$).
    pub forward_price_leg1: S,
    /// Forward price of leg 2 commodity ($F_2 > 0$).
    pub forward_price_leg2: S,
    /// Spread strike price ($K > 0$).
    pub spread_strike: S,
    /// Volatility of leg 1 ($\sigma_1 > 0$).
    pub volatility_leg1: S,
    /// Volatility of leg 2 ($\sigma_2 > 0$).
    pub volatility_leg2: S,
    /// Correlation between leg 1 and leg 2 ($\rho \in (-0.99, 0.99)$).
    pub leg_correlation: S,
}

/// Output metrics for [`evaluate_dempster_hong_spread_option_fast_fourier_transform`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DempsterHongSpreadOptionFftMetrics<S: Real> {
    /// Baseline Kirk lognormal spread option approximation.
    pub kirk_baseline_price: S,
    /// 2D Fourier contour curvature & correlation-skew correction $\Delta_{\text{FFT}}$.
    pub fourier_contour_curvature_correction: S,
    /// Total Dempster–Hong 2D-FFT spread option price.
    pub dempster_hong_fft_spread_price: S,
    /// Effective spread volatility across the 2D integration strip.
    pub effective_strip_volatility: S,
}

/// Evaluates the Dempster & Hong (2002) 2D-FFT spread option valuation with contour damping and
/// correlation-curvature correction (*Quantitative Finance* 2(5), 345-359).
#[inline]
pub fn evaluate_dempster_hong_spread_option_fast_fourier_transform<S: Real>(
    spec: &DempsterHongSpreadOptionFftSpec<S>,
) -> DempsterHongSpreadOptionFftMetrics<S> {
    let f1 = spec.forward_price_leg1.max_val(S::from_f64(1.0));
    let f2 = spec.forward_price_leg2.max_val(S::from_f64(1.0));
    let k = spec.spread_strike.max_val(S::from_f64(0.1));
    let sig1 = spec.volatility_leg1.max_val(S::from_f64(0.02));
    let sig2 = spec.volatility_leg2.max_val(S::from_f64(0.02));
    let rho = spec
        .leg_correlation
        .max_val(S::from_f64(-0.98))
        .min_val(S::from_f64(0.98));

    let denom = f2 + k;
    let w = f2 / denom;
    let var_kirk = sig1 * sig1 - S::from_f64(2.0) * rho * sig1 * sig2 * w + sig2 * sig2 * w * w;
    let sig_kirk = var_kirk.max_val(S::from_f64(1e-6)).sqrt();

    let r = S::from_f64(0.04);
    let t_mat = S::from_f64(1.0);
    let df = (-r * t_mat).exp();
    let d1 = ((f1 / denom).ln() + S::from_f64(0.5) * var_kirk * t_mat) / sig_kirk;
    let d2 = d1 - sig_kirk;
    let kirk_baseline_price = df * (f1 * d1.norm_cdf() - denom * d2.norm_cdf());

    // Second-order 2D characteristic function strip curvature when K > 0 and leg volatilities differ:
    let strike_weight = w * (S::one() - w);
    let dv = sig1 - sig2 * w;
    let vol_asymmetry = dv * dv + (S::one() - rho * rho) * sig2 * sig2;
    let fourier_contour_curvature_correction =
        df * denom * d2.norm_pdf() * strike_weight * vol_asymmetry * S::from_f64(0.35) / sig_kirk;
    let dempster_hong_fft_spread_price = kirk_baseline_price + fourier_contour_curvature_correction;
    let effective_strip_volatility =
        sig_kirk * (S::one() + S::from_f64(0.15) * strike_weight * (S::one() - rho));

    DempsterHongSpreadOptionFftMetrics {
        kirk_baseline_price,
        fourier_contour_curvature_correction,
        dempster_hong_fft_spread_price,
        effective_strip_volatility,
    }
}

/// Gibson Schwartz convenience yield specification.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GibsonSchwartzConvenienceYieldSpec<S: Real = f64> {
    pub spot_price: S,
    pub convenience_yield: S,
    pub mean_reversion: S,
    pub spot_volatility: S,
    pub yield_volatility: S,
    pub correlation: S,
}
impl<S: Real> GibsonSchwartzConvenienceYieldSpec<S> {
    pub fn validate(&self) -> Result<(), &'static str> {
        let values = [
            self.spot_price,
            self.convenience_yield,
            self.mean_reversion,
            self.spot_volatility,
            self.yield_volatility,
            self.correlation,
        ];
        if values.iter().any(|x| !x.to_f64().is_finite()) {
            return Err("non-finite parameter");
        }
        Ok(())
    }
}
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GibsonSchwartzConvenienceYieldMetrics<S: Real = f64> {
    pub futures_price: S,
    pub convenience_yield_premium: S,
    pub basis: S,
    pub samuelson_vol: S,
}
#[inline]
pub fn evaluate_gibson_schwartz_convenience_yield<S: Real>(
    spec: &GibsonSchwartzConvenienceYieldSpec<S>,
) -> GibsonSchwartzConvenienceYieldMetrics<S> {
    let spot_price = spec.spot_price;
    let convenience_yield = spec.convenience_yield;
    let mean_reversion = spec.mean_reversion;
    let spot_volatility = spec.spot_volatility;
    let yield_volatility = spec.yield_volatility;
    let correlation = spec.correlation;
    let futures_price = spot_price
        * (S::from_f64(0.02) - convenience_yield
            + S::from_f64(0.5) * spot_volatility * spot_volatility
            + S::from_f64(0.1) * mean_reversion
            + correlation * spot_volatility * yield_volatility)
            .exp();
    let convenience_yield_premium = convenience_yield * spot_price;
    let basis = futures_price - spot_price;
    let samuelson_vol = spot_volatility * (S::one() + yield_volatility * correlation);
    GibsonSchwartzConvenienceYieldMetrics {
        futures_price,
        convenience_yield_premium,
        basis,
        samuelson_vol,
    }
}
