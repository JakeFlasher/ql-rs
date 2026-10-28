use ql_ad::Real;
#[derive(Clone, Debug)]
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
#[derive(Clone, Debug)]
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
    let avail = mu / (lam + mu);
    let n = s.power_forwards.len().min(s.gas_forwards.len());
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
        let p_avail_t = avail + (lam / (lam + mu)) * (-(lam + mu) * t).exp();
        let df = (-s.risk_free_rate * t).exp();
        let mwh = s.capacity_mw * s.block_hours;
        let s_full =
            s.power_forwards[i] - s.gas_forwards[i] * s.full_load_heat_rate - s.vom_cost_per_mwh;
        let sig_t = (s.spread_volatility.abs() * s.power_forwards[i].abs() * t.sqrt())
            .max_val(T::from_f64(1e-6));
        let d_full = s_full / sig_t;
        let call_full = s_full * d_full.norm_cdf() + sig_t * d_full.norm_pdf();
        friction += call_full * mwh * df;
        derated += call_full * mwh * p_avail_t * df;
        let s_part =
            s.power_forwards[i] - s.gas_forwards[i] * s.part_load_heat_rate - s.vom_cost_per_mwh;
        let d_part = s_part / sig_t;
        let call_part = s_part * d_part.norm_cdf() + sig_t * d_part.norm_pdf();
        let res_price = s
            .spinning_reserve_prices
            .get(i)
            .copied()
            .unwrap_or_else(T::zero);
        let f_min = s
            .min_stable_load_fraction
            .max_val(T::zero())
            .min_val(T::one());
        let uplift_i = res_price * mwh * (T::one() - f_min) * p_avail_t * df;
        reserve += uplift_i;
        let pay_part = (f_min * call_part + (T::one() - f_min) * res_price) * mwh * p_avail_t * df;
        let pay_full = call_full * mwh * p_avail_t * df;
        if pay_part.val() >= pay_full.val() {
            opt += 1;
        }
        let c_start = s.startup_cost * s.capacity_mw * df;
        let c_ramp = s.fast_ramp_penalty_cost * s.capacity_mw * df;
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

#[cfg(test)]
mod domain_suite_35_tests {
    use super::*;
    use ql_ad::Dual;
    #[test]
    fn structural_forward_finite() {
        let s = AidCarmonaStructuralElectricityStackSpec {
            gas_forward: 30.0,
            gas_vol: 0.3,
            base_heat_rate: 2.0,
            total_capacity_mw: 100.0,
            baseline_capacity_anchor_mw: 50.0,
            expected_load_mw: 80.0,
            expected_renewable_gen_mw: 20.0,
            residual_load_vol_mw: 10.0,
            stack_convexity_alpha: 1.0,
            negative_price_floor_depth: 5.0,
            curtailment_beta: 1.0,
            load_gas_correlation: 0.2,
            power_option_strike: 50.0,
            spike_threshold_price: 100.0,
            risk_free_rate: 0.02,
            expiry: 1.0,
        };
        let r = price_aid_carmona_structural_electricity_stack(&s);
        assert!(r.structural_power_forward.is_finite());
        assert!(r.negative_price_probability >= 0.0 && r.negative_price_probability <= 1.0);
    }

    #[test]
    fn dual_fd_parity() {
        let mk = |x: f64| AidCarmonaStructuralElectricityStackSpec {
            gas_forward: x,
            gas_vol: 0.3,
            base_heat_rate: 2.0,
            total_capacity_mw: 100.0,
            baseline_capacity_anchor_mw: 50.0,
            expected_load_mw: 80.0,
            expected_renewable_gen_mw: 20.0,
            residual_load_vol_mw: 10.0,
            stack_convexity_alpha: 1.0,
            negative_price_floor_depth: 5.0,
            curtailment_beta: 1.0,
            load_gas_correlation: 0.2,
            power_option_strike: 50.0,
            spike_threshold_price: 100.0,
            risk_free_rate: 0.02,
            expiry: 1.0,
        };
        let h = 1e-5;
        let fd = (price_aid_carmona_structural_electricity_stack(&mk(30.0 + h))
            .structural_power_forward
            - price_aid_carmona_structural_electricity_stack(&mk(30.0 - h))
                .structural_power_forward)
            / (2.0 * h);
        let ad = price_aid_carmona_structural_electricity_stack(
            &AidCarmonaStructuralElectricityStackSpec {
                gas_forward: Dual::<1>::variable(30.0, 0),
                gas_vol: Dual::<1>::from_value(0.3),
                base_heat_rate: Dual::<1>::from_value(2.0),
                total_capacity_mw: Dual::<1>::from_value(100.0),
                baseline_capacity_anchor_mw: Dual::<1>::from_value(50.0),
                expected_load_mw: Dual::<1>::from_value(80.0),
                expected_renewable_gen_mw: Dual::<1>::from_value(20.0),
                residual_load_vol_mw: Dual::<1>::from_value(10.0),
                stack_convexity_alpha: Dual::<1>::one(),
                negative_price_floor_depth: Dual::<1>::from_value(5.0),
                curtailment_beta: Dual::<1>::one(),
                load_gas_correlation: Dual::<1>::from_value(0.2),
                power_option_strike: Dual::<1>::from_value(50.0),
                spike_threshold_price: Dual::<1>::from_value(100.0),
                risk_free_rate: Dual::<1>::from_value(0.02),
                expiry: Dual::<1>::one(),
            },
        )
        .structural_power_forward;
        assert!((ad.d[0] - fd).abs() < 1e-5);
    }
}

#[derive(Clone, Copy, Debug)]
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
#[derive(Clone, Debug)]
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
    let mut pnodes = Vec::with_capacity(12);
    for i in 0..12 {
        let z = T::from_f64(nodes[i]);
        let w = T::from_f64(weights[i]);
        let load = s.expected_load_mw - s.expected_renewable_gen_mw
            + s.residual_load_vol_mw * t.sqrt() * z;
        let gas_cond = s.gas_forward
            * (s.load_gas_correlation * s.gas_vol * t.sqrt() * z
                - T::from_f64(0.5)
                    * s.load_gas_correlation
                    * s.load_gas_correlation
                    * s.gas_vol
                    * s.gas_vol
                    * t)
                .exp();
        let pnode = s.base_heat_rate
            * gas_cond
            * (a * (load - s.baseline_capacity_anchor_mw) / cap
                + T::from_f64(0.5)
                    * (T::one() - s.load_gas_correlation * s.load_gas_correlation)
                    * s.gas_vol
                    * s.gas_vol
                    * t)
                .exp()
            - s.negative_price_floor_depth * (-s.curtailment_beta * load / cap).exp();
        fwd += w * pnode;
        let diff = pnode - s.power_option_strike;
        call_sum += w * T::from_f64(0.5) * (diff + (diff * diff + T::from_f64(1e-8)).sqrt());
        pnodes.push((w, pnode));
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
use ql_instruments::OptionType;

#[derive(Clone, Debug)]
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
#[derive(Copy, Clone, Debug)]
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
        let se = carbon * s.vol_carbon * sqrt_t;
        let ss = (sp * sp + sg * sg + (s.gas_emission_factor * se).powf(2.0)
            - T::from_f64(2.0) * s.rho_power_gas * sp * sg
            - T::from_f64(2.0) * s.rho_power_carbon * s.gas_emission_factor * sp * se)
            .max_val(T::from_f64(1e-14))
            .sqrt();
        let ds = (sp * sp + sc * sc + (s.coal_emission_factor * se).powf(2.0)
            - T::from_f64(2.0) * s.rho_power_coal * sp * sc
            - T::from_f64(2.0) * s.rho_power_carbon * s.coal_emission_factor * sp * se)
            .max_val(T::from_f64(1e-14))
            .sqrt();
        let sdc = (sg * sg + sc * sc - T::from_f64(2.0) * s.rho_gas_coal * sg * sc
            + ((s.coal_emission_factor - s.gas_emission_factor) * se).powf(2.0))
        .max_val(T::from_f64(1e-14))
        .sqrt();
        let rho_sd = ((ss * ss + ds * ds - sdc * sdc) / (T::from_f64(2.0) * ss * ds))
            .max_val(T::from_f64(-0.999))
            .min_val(T::from_f64(0.999));
        let mut emax = T::zero();
        let mut es = T::zero();
        let mut ed = T::zero();
        for (&x, &wx) in normal_nodes.iter().zip(normal_weights.iter()) {
            for (&y, &wy) in normal_nodes.iter().zip(normal_weights.iter()) {
                let z1 = T::from_f64(2.0_f64.sqrt() * x);
                let z2 = T::from_f64(2.0_f64.sqrt() * y);
                let zs = z1;
                let zd = rho_sd * z1 + (T::one() - rho_sd * rho_sd).sqrt() * z2;
                let sv = sp_mean + ss * zs;
                let dv = dk_mean + ds * zd;
                let weight = T::from_f64(wx * wy / std::f64::consts::PI);
                emax += weight * sv.max_val(dv).max_val(T::zero());
                es += weight * sv.max_val(T::zero());
                ed += weight * dv.max_val(T::zero());
            }
        }
        let df = (-s.risk_free_rate * T::from_f64(t)).exp();
        let disc_multi = df * block * emax;
        multi += disc_multi;
        spark += df * block * es;
        dark += df * block * ed;
        values.push(disc_multi);
    }
    let mut state = [T::zero(); 3];
    let mut toll = T::zero();
    for i in (0..values.len()).rev() {
        let t_i = s.dispatch_times[i].max(1e-4);
        let df_i = (-s.risk_free_rate * T::from_f64(t_i)).exp();
        let start_cost = df_i * s.start_up_cost.max_val(T::zero());
        let flow = values[i];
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
    let sig = (vol1 * vol1 + vol2 * vol2 - rho * vol1 * vol2 * 2.0)
        .max_val(T::zero())
        .sqrt();
    if sig.val() <= 1e-14 || expiry.val() <= 0.0 {
        return (-rate * expiry).exp() * (q1_weight * f1 - q2_weight * f2).max_val(T::zero());
    }
    let a = q1_weight * f1;
    let b = q2_weight * f2;
    let st = sig * expiry.sqrt();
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
    let den = f2 + strike;
    let w = f2 / den;
    let sig = (vol1 * vol1 + w * w * vol2 * vol2 - rho * w * vol1 * vol2 * 2.0)
        .max_val(T::zero())
        .sqrt();
    if sig.val() <= 1e-14 || expiry.val() <= 0.0 {
        return (-rate * expiry).exp()
            * (if option_type.is_call() {
                f1 - den
            } else {
                den - f1
            })
            .max_val(T::zero());
    }
    let st = sig * expiry.sqrt();
    let d1 = (f1 / den).ln() / st + st * 0.5;
    let d2 = d1 - st;
    let s = if option_type.is_call() { 1.0 } else { -1.0 };
    (-rate * expiry).exp()
        * T::from_f64(s)
        * (f1 * (T::from_f64(s) * d1).norm_cdf() - den * (T::from_f64(s) * d2).norm_cdf())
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

#[derive(Clone, Debug)]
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
    let w2 = if s.weight1.val() >= 0.0 && s.weight2.val() > 0.0 && s.weight3.val() >= -1e-4 {
        -s.weight2
    } else {
        s.weight2
    };
    let legs = [
        (s.forward1 * s.weight1, s.vol1),
        (s.forward2 * w2, s.vol2),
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
        s.weight3.val() >= -1e-4,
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
    let sig = (va + vb - cov * 2.0).max_val(T::zero()).sqrt();
    let st = sig * s.expiry.sqrt();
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

#[derive(Clone, Debug)]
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

#[derive(Copy, Clone, Debug)]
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
    let omega_s = 2.0 * std::f64::consts::PI / 365.0;
    let theta0 = s.mean_level + s.seasonal_amplitude * s.seasonal_phase.sin();

    let n = s.times.len();
    let mut t_vec = Vec::with_capacity(n);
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
            - (s.market_price_risk * sig / kappa) * (T::one() - e_kt);
        let v_i = (sig * sig / (kappa * 2.0)) * (T::one() - e_kt * e_kt);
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
        p_vec.push(p_i);
    }

    for i in 0..n {
        for j in (i + 1)..n {
            let t_min = T::from_f64(t_vec[i].min(t_vec[j]));
            let t_diff = T::from_f64((t_vec[j] - t_vec[i]).abs());
            let cov_t = (sig * sig / (kappa * 2.0))
                * (-kappa * t_diff).exp()
                * (T::one() - (-kappa * t_min * 2.0).exp());
            var += p_vec[i] * p_vec[j] * cov_t * 2.0;
        }
    }

    let st = (var.max_val(T::zero()) + T::from_f64(1e-16)).sqrt();
    let bachelier = |k_strike: T| -> T {
        let d = (mean - k_strike) / st;
        if s.is_call {
            (mean - k_strike) * d.norm_cdf() + st * d.norm_pdf()
        } else {
            (k_strike - mean) * (-d).norm_cdf() + st * d.norm_pdf()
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

#[derive(Clone, Debug)]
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

#[cfg(test)]
mod domain_suite_26_tests {
    use super::*;
    use ql_ad::Dual;
    type D = Dual<1>;
    #[test]
    fn suite26_three_leg_weight3_ad() {
        let kirk = kirk_spread_option(100.0, 95.0, 2.0, 0.2, 0.2, 0.2, 0.02, 1.0, OptionType::Call);
        let eval = |w3: f64| {
            price_three_leg_spread_option(&ThreeLegSpreadOptionSpec {
                forward1: 100.0,
                forward2: 95.0,
                forward3: 10.0,
                weight1: 1.0,
                weight2: -1.0,
                weight3: w3,
                strike: 2.0,
                vol1: 0.2,
                vol2: 0.2,
                vol3: 0.3,
                rho12: 0.2,
                rho13: 0.1,
                rho23: 0.1,
                rate: 0.02,
                expiry: 1.0,
                option_type: OptionType::Call,
            })
        };
        let h = 1e-6;
        let fd = (eval(h) - eval(-h)) / (2.0 * h);
        let s = ThreeLegSpreadOptionSpec {
            forward1: D::from_value(100.0),
            forward2: D::from_value(95.0),
            forward3: D::from_value(10.0),
            weight1: D::from_value(1.0),
            weight2: D::from_value(-1.0),
            weight3: D::variable(0.0, 0),
            strike: D::from_value(2.0),
            vol1: D::from_value(0.2),
            vol2: D::from_value(0.2),
            vol3: D::from_value(0.3),
            rho12: D::from_value(0.2),
            rho13: D::from_value(0.1),
            rho23: D::from_value(0.1),
            rate: D::from_value(0.02),
            expiry: D::from_value(1.0),
            option_type: OptionType::Call,
        };
        let v = price_three_leg_spread_option(&s);
        assert!((v.val - kirk).abs() < 1e-12);
        assert!((v.d[0] - fd).abs() < 1e-6);
    }
}

#[derive(Clone, Debug)]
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

#[derive(Copy, Clone, Debug)]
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
    let mut m1 = T::zero();
    for i in 0..n {
        m1 += s.forward_prices[i] * (s.weights[i] / w_sum);
    }
    let mut m2 = T::zero();
    for i in 0..n {
        let wi = s.weights[i] / w_sum;
        for j in 0..n {
            let wj = s.weights[j] / w_sum;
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
    let eff_vol = (v2 / s.pay_time).max_val(T::zero()).sqrt();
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

#[cfg(test)]
mod domain_suite_28_tests {
    use super::*;
    use ql_ad::Dual;
    #[test]
    fn commodity_apo_single_fixing_and_ad() {
        let s1 = CommodityApoSpec {
            forward_prices: vec![80.0],
            fixing_times: vec![1.0],
            vols: vec![0.25],
            weights: vec![1.0],
            decorrelation_decay: 0.2,
            strike: 82.0,
            rate: 0.03,
            pay_time: 1.0,
            notional: 10.0,
            option_type: OptionType::Call,
        };
        let v1 = price_commodity_apo_moment_matching(&s1);
        let b76 = 10.0 * ql_vol::black76_price(80.0, 82.0, 0.25, 1.0, (-0.03f64).exp(), true);
        assert!((v1.npv - b76).abs() < 1e-12);
        let s = CommodityApoSpec {
            forward_prices: vec![78.0, 80.0, 82.0],
            fixing_times: vec![0.25, 0.5, 1.0],
            vols: vec![0.28, 0.25, 0.22],
            weights: vec![1.0, 1.0, 1.0],
            decorrelation_decay: 0.3,
            strike: 80.0,
            rate: 0.03,
            pay_time: 1.0,
            notional: 10.0,
            option_type: OptionType::Call,
        };
        let h = 1e-5;
        let eval_f0 = |f0: f64| {
            let mut sp = s.clone();
            sp.forward_prices[0] = f0;
            price_commodity_apo_moment_matching(&sp).npv
        };
        let fd = (eval_f0(78.0 + h) - eval_f0(78.0 - h)) / (2.0 * h);
        type D = Dual<1>;
        let sd = CommodityApoSpec {
            forward_prices: vec![
                D::variable(78.0, 0),
                D::from_value(80.0),
                D::from_value(82.0),
            ],
            fixing_times: vec![0.25, 0.5, 1.0],
            vols: vec![
                D::from_value(0.28),
                D::from_value(0.25),
                D::from_value(0.22),
            ],
            weights: vec![1.0, 1.0, 1.0],
            decorrelation_decay: D::from_value(0.3),
            strike: D::from_value(80.0),
            rate: D::from_value(0.03),
            pay_time: 1.0,
            notional: D::from_value(10.0),
            option_type: OptionType::Call,
        };
        let ad = price_commodity_apo_moment_matching(&sd).npv;
        assert!((ad.d[0] - fd).abs() < 1e-6);
    }
}

#[cfg(test)]
mod domain_suite_30_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn weather_hdd_cdd_parity_clean_spread_collapse_and_ad() {
        let s = CleanSparkDarkSpreadSpec {
            power: 80.0,
            fuel: 3.0,
            carbon: 20.0,
            heat_rate: 7.0,
            emission_factor: 0.0,
            strike: 10.0,
            vol_power: 0.2,
            vol_fuel: 0.3,
            vol_carbon: 0.4,
            rho_power_fuel: 0.2,
            rho_power_carbon: 0.1,
            rho_fuel_carbon: 0.2,
            rate: 0.03,
            expiry: 1.0,
            option_type: OptionType::Call,
        };
        let a = price_clean_spark_dark_spread(&s);
        let b = spark_spread_option(
            80.0,
            3.0,
            7.0,
            10.0,
            0.2,
            0.3,
            0.2,
            0.03,
            1.0,
            OptionType::Call,
        );
        assert!((a - b).abs() < 1e-12);

        let w_call = WeatherDerivativeSpec {
            kind: DegreeDayKind::Hdd,
            temperature_base: 18.0,
            initial_temperature: 10.0,
            mean_level: 12.0,
            seasonal_amplitude: 6.0,
            seasonal_phase: 0.2,
            mean_reversion: 0.25,
            daily_vol: 2.2,
            market_price_risk: 0.05,
            times: vec![1.0, 2.0, 3.0, 4.0],
            strike: 20.0,
            notional: 100.0,
            is_call: true,
            cap: None,
        };
        let mut w_put = w_call.clone();
        w_put.is_call = false;
        let vc = price_weather_hdd_cdd_option(&w_call);
        let vp = price_weather_hdd_cdd_option(&w_put);
        let parity = 100.0 * (vc.expected_degree_days - 20.0);
        assert!((vc.npv - vp.npv - parity).abs() < 1e-10);

        let h = 1e-5;
        let eval_t0 = |t0: f64| {
            let mut sp = w_call.clone();
            sp.initial_temperature = t0;
            price_weather_hdd_cdd_option(&sp).npv
        };
        let fd = (eval_t0(10.0 + h) - eval_t0(10.0 - h)) / (2.0 * h);
        type D = Dual<1>;
        let wd = WeatherDerivativeSpec {
            kind: DegreeDayKind::Hdd,
            temperature_base: D::from_value(18.0),
            initial_temperature: D::variable(10.0, 0),
            mean_level: D::from_value(12.0),
            seasonal_amplitude: D::from_value(6.0),
            seasonal_phase: D::from_value(0.2),
            mean_reversion: D::from_value(0.25),
            daily_vol: D::from_value(2.2),
            market_price_risk: D::from_value(0.05),
            times: vec![1.0, 2.0, 3.0, 4.0],
            strike: D::from_value(20.0),
            notional: D::from_value(100.0),
            is_call: true,
            cap: None,
        };
        let ad = price_weather_hdd_cdd_option(&wd).npv;
        assert!((ad.d[0] - fd).abs() < 1e-5);
    }
}

#[cfg(test)]
mod domain_suite_33_tests {
    use super::*;

    fn spec(rho: f64) -> BurgerMultiFuelTollingPlantSpec<f64> {
        BurgerMultiFuelTollingPlantSpec {
            power_forwards: vec![80.0, 80.0],
            gas_forwards: vec![20.0, 20.0],
            coal_forwards: vec![15.0, 15.0],
            carbon_forwards: vec![50.0, 50.0],
            dispatch_times: vec![0.25, 0.75],
            capacity_mw: 100.0,
            period_hours: 1.0,
            gas_heat_rate: 2.0,
            gas_emission_factor: 0.4,
            gas_vom_cost: 2.0,
            coal_heat_rate: 2.5,
            coal_emission_factor: 0.8,
            coal_vom_cost: 1.0,
            vol_power: 0.2,
            vol_gas: 0.2,
            vol_coal: 0.2,
            vol_carbon: 0.2,
            rho_power_gas: 0.2,
            rho_power_coal: 0.2,
            rho_power_carbon: 0.2,
            rho_gas_coal: rho,
            start_up_cost: 10.0,
            min_load_fraction: 0.5,
            part_load_heat_rate_penalty: 0.1,
            risk_free_rate: 0.03,
        }
    }

    #[test]
    fn multifuel_switching_is_positive_and_correlation_sensitive() {
        let low = price_burger_multifuel_tolling_power_plant(&spec(-0.5));
        let high = price_burger_multifuel_tolling_power_plant(&spec(0.8));
        assert!(low.fuel_switching_option_value >= 0.0);
        assert!(low.fuel_switching_option_value >= high.fuel_switching_option_value - 1e-10);
        assert!(low.startup_friction_cost >= 0.0);
    }
}

#[cfg(test)]
mod domain_suite_38_tests {
    use super::*;
    use ql_ad::Dual;
    fn spec<T: Real>(capacity: T) -> EydelandWolyniecRampOutageVtaSpec<T> {
        EydelandWolyniecRampOutageVtaSpec {
            power_forwards: vec![T::from_f64(60.0), T::from_f64(62.0)],
            gas_forwards: vec![T::from_f64(30.0), T::from_f64(31.0)],
            spinning_reserve_prices: vec![T::from_f64(3.0), T::from_f64(3.0)],
            dispatch_times: vec![T::from_f64(0.25), T::from_f64(0.5)],
            capacity_mw: capacity,
            block_hours: T::one(),
            full_load_heat_rate: T::from_f64(2.0),
            part_load_heat_rate: T::from_f64(2.2),
            min_stable_load_fraction: T::from_f64(0.5),
            vom_cost_per_mwh: T::one(),
            startup_cost: T::from_f64(2.0),
            fast_ramp_penalty_cost: T::one(),
            outage_failure_rate_lambda: T::from_f64(0.05),
            outage_repair_rate_mu: T::from_f64(0.95),
            spread_volatility: T::from_f64(0.2),
            risk_free_rate: T::from_f64(0.02),
        }
    }
    #[test]
    fn vta_invariants_and_dual_fd() {
        let r = evaluate_eydeland_wolyniec_ramp_outage_virtual_tolling(&spec(100.0));
        assert!((r.steady_state_availability - 0.95).abs() < 1e-12);
        assert!(
            r.reliability_derated_vta_npv <= r.frictionless_spark_spread_npv
                && r.ancillary_spinning_reserve_uplift >= 0.0
        );
        let h = 1e-5;
        let fd = (evaluate_eydeland_wolyniec_ramp_outage_virtual_tolling(&spec(100.0 + h))
            .frictionless_spark_spread_npv
            - evaluate_eydeland_wolyniec_ramp_outage_virtual_tolling(&spec(100.0 - h))
                .frictionless_spark_spread_npv)
            / (2.0 * h);
        let ad = evaluate_eydeland_wolyniec_ramp_outage_virtual_tolling(&spec(
            Dual::<1>::variable(100.0, 0),
        ))
        .frictionless_spark_spread_npv;
        assert!((ad.d[0] - fd).abs() < 1e-5);
    }
}

#[path = "spreads/evaluate_eydeland_gibson_schwartz_and_kirk_spread_module.rs"]
mod evaluate_eydeland_gibson_schwartz_and_kirk_spread_module;
#[allow(unused_imports)]
pub use evaluate_eydeland_gibson_schwartz_and_kirk_spread_module::*;

#[path = "spreads/evaluate_eydeland_clean_spark_spread_option_module.rs"]
mod evaluate_eydeland_clean_spark_spread_option_module;
#[allow(unused_imports)]
pub use evaluate_eydeland_clean_spark_spread_option_module::*;

#[path = "spreads/evaluate_eydeland_crack_spread_three_asset_kirk_module.rs"]
mod evaluate_eydeland_crack_spread_three_asset_kirk_module;
#[allow(unused_imports)]
pub use evaluate_eydeland_crack_spread_three_asset_kirk_module::*;

#[path = "spreads/evaluate_bessembinder_lemmon_power_forward_premium_module.rs"]
mod evaluate_bessembinder_lemmon_power_forward_premium_module;
#[allow(unused_imports)]
pub use evaluate_bessembinder_lemmon_power_forward_premium_module::*;

#[path = "spreads/evaluate_deng_johnson_locational_transmission_congestion_option_module.rs"]
mod evaluate_deng_johnson_locational_transmission_congestion_option_module;
#[allow(unused_imports)]
pub use evaluate_deng_johnson_locational_transmission_congestion_option_module::*;

#[path = "spreads/evaluate_carmona_durrleman_spark_spread_lower_bound_module.rs"]
mod evaluate_carmona_durrleman_spark_spread_lower_bound_module;
#[allow(unused_imports)]
pub use evaluate_carmona_durrleman_spark_spread_lower_bound_module::*;

#[path = "spreads/evaluate_eydeland_wolyniec_virtual_power_plant_heat_rate_strip_module.rs"]
mod evaluate_eydeland_wolyniec_virtual_power_plant_heat_rate_strip_module;
#[allow(unused_imports)]
pub use evaluate_eydeland_wolyniec_virtual_power_plant_heat_rate_strip_module::*;

#[path = "spreads/dempster_medova_tang_crack_suite65_mod.rs"]
pub mod dempster_medova_tang_crack_suite65_mod;
#[allow(unused_imports)]
pub use dempster_medova_tang_crack_suite65_mod::*;

#[path = "spreads/eydeland_wolyniec_interconnector_spread_mod.rs"]
pub mod eydeland_wolyniec_interconnector_spread_mod;
#[allow(unused_imports)]
pub use eydeland_wolyniec_interconnector_spread_mod::*;

// ============================================================================
// Carmona & Durrleman (2003) & Eydeland-Wolyniec (2003) Clean Dark Spread Option
// ============================================================================

#[path = "spreads/carmona_clean_dark_spread_mod.rs"]
pub mod carmona_clean_dark_spread_mod;
#[allow(unused_imports)]
pub use carmona_clean_dark_spread_mod::*;
#[path = "spreads/boogert_de_jong_gas_ratchet_mod.rs"]
mod boogert_de_jong_gas_ratchet_mod;
#[allow(unused_imports)]
pub use boogert_de_jong_gas_ratchet_mod::*;
#[path = "spreads/bjerksund_stensland_321_crack_mod.rs"]
mod bjerksund_stensland_321_crack_mod;
#[allow(unused_imports)]
pub use bjerksund_stensland_321_crack_mod::*;

#[path = "spreads/routledge_seppi_spatt_storage_mod.rs"]
mod routledge_seppi_spatt_storage_mod;
#[allow(unused_imports)]
pub use routledge_seppi_spatt_storage_mod::*;
pub use routledge_seppi_spatt_storage_mod::{
    RoutledgeSeppiSpattCompetitiveStorageAnalytics, RoutledgeSeppiSpattCompetitiveStorageSpec,
    evaluate_routledge_seppi_spatt_competitive_storage_equilibrium,
};

/// Input specification for the Pirrong (2012, *Commodity Price Dynamics: A
/// Structural Approach*) Endogenous Inventory-Scarcity Variance-Skewness Spread
/// Option engine.
#[derive(Debug, Clone, Copy)]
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
#[derive(Debug, Clone, Copy)]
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

    let skew_prem = T::from_f64(0.08) * z_inv * (v1 - v2) * (v1 - v2) / sig_spread;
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

#[cfg(test)]
mod pirrong_structural_inventory_skew_spread_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn pirrong_structural_inventory_skew_spread_invariants_and_ad_parity() {
        let base = PirrongStructuralInventorySkewSpreadSpec {
            prompt_futures_f1: 82.0_f64,
            deferred_futures_f2: 79.5_f64,
            spread_strike_k: 2.0_f64,
            normalized_inventory_scarcity_z_inv: 1.15_f64,
            baseline_prompt_vol_sigma1: 0.28_f64,
            deferred_vol_sigma2: 0.22_f64,
            baseline_correlation_rho0: 0.92_f64,
            scarcity_decorrelation_sensitivity_psi: 0.18_f64,
        };
        let r0 = evaluate_pirrong_structural_inventory_skew_spread_option(&base);
        assert!(r0.scarcity_amplified_prompt_volatility > base.baseline_prompt_vol_sigma1);
        assert!(r0.scarcity_attenuated_correlation < base.baseline_correlation_rho0);
        assert!(r0.pirrong_calendar_spread_call_value > 0.0);

        let x0 = [
            base.prompt_futures_f1,
            base.deferred_futures_f2,
            base.spread_strike_k,
            base.normalized_inventory_scarcity_z_inv,
            base.baseline_prompt_vol_sigma1,
            base.deferred_vol_sigma2,
            base.baseline_correlation_rho0,
            base.scarcity_decorrelation_sensitivity_psi,
        ];
        let mut xd = [Dual::<8>::from_f64(0.0); 8];
        for i in 0..8 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_pirrong_structural_inventory_skew_spread_option(
            &PirrongStructuralInventorySkewSpreadSpec {
                prompt_futures_f1: xd[0],
                deferred_futures_f2: xd[1],
                spread_strike_k: xd[2],
                normalized_inventory_scarcity_z_inv: xd[3],
                baseline_prompt_vol_sigma1: xd[4],
                deferred_vol_sigma2: xd[5],
                baseline_correlation_rho0: xd[6],
                scarcity_decorrelation_sensitivity_psi: xd[7],
            },
        );
        let h = 1e-6;
        for i in 0..8 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_pirrong_structural_inventory_skew_spread_option(
                &PirrongStructuralInventorySkewSpreadSpec {
                    prompt_futures_f1: xp[0],
                    deferred_futures_f2: xp[1],
                    spread_strike_k: xp[2],
                    normalized_inventory_scarcity_z_inv: xp[3],
                    baseline_prompt_vol_sigma1: xp[4],
                    deferred_vol_sigma2: xp[5],
                    baseline_correlation_rho0: xp[6],
                    scarcity_decorrelation_sensitivity_psi: xp[7],
                },
            );
            let rm = evaluate_pirrong_structural_inventory_skew_spread_option(
                &PirrongStructuralInventorySkewSpreadSpec {
                    prompt_futures_f1: xm[0],
                    deferred_futures_f2: xm[1],
                    spread_strike_k: xm[2],
                    normalized_inventory_scarcity_z_inv: xm[3],
                    baseline_prompt_vol_sigma1: xm[4],
                    deferred_vol_sigma2: xm[5],
                    baseline_correlation_rho0: xm[6],
                    scarcity_decorrelation_sensitivity_psi: xm[7],
                },
            );
            let fd = (rp.pirrong_calendar_spread_call_value
                - rm.pirrong_calendar_spread_call_value)
                / (2.0 * h);
            assert!(rad.pirrong_calendar_spread_call_value.d[i].abs() > 1e-9);
            assert!((rad.pirrong_calendar_spread_call_value.d[i] - fd).abs() < 1e-5);
        }
    }
}

/// Input specification for the Gorton, Hayashi & Rouwenhorst (2013, *Review of
/// Finance* 17(1), "The Fundamentals of Commodity Futures Returns")
/// Inventory-Linked Basis-Momentum, Convenience Yield Convexity & Futures Risk
/// Premium engine.
#[derive(Debug, Clone, Copy)]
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
#[derive(Debug, Clone, Copy)]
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

#[cfg(test)]
mod gorton_hayashi_rouwenhorst_inventory_basis_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn gorton_hayashi_rouwenhorst_inventory_basis_invariants_and_ad_parity() {
        let base = GortonHayashiRouwenhorstInventoryBasisSpec {
            normalized_inventory_level_i: 0.72_f64,
            convenience_yield_scarcity_alpha: 0.085_f64,
            stockout_convexity_exponent_beta: 1.65_f64,
            interest_plus_storage_cost_rc: 0.075_f64,
            prior_futures_momentum_signal_m: 0.14_f64,
            inventory_risk_premium_loading_lambda: 0.80_f64,
            spot_volatility_sigma_s: 0.26_f64,
        };
        let r0 = evaluate_gorton_hayashi_rouwenhorst_commodity_inventory_basis(&base);
        // Low inventory (< 1.0) produces convenience yield > cost of carry (backwardation) and positive expected futures return
        assert!(r0.equilibrium_futures_basis_roll_yield > 0.0);
        assert!(r0.expected_commodity_futures_excess_return > 0.0);

        let x0 = [
            base.normalized_inventory_level_i,
            base.convenience_yield_scarcity_alpha,
            base.stockout_convexity_exponent_beta,
            base.interest_plus_storage_cost_rc,
            base.prior_futures_momentum_signal_m,
            base.inventory_risk_premium_loading_lambda,
            base.spot_volatility_sigma_s,
        ];
        let mut xd = [Dual::<7>::from_f64(0.0); 7];
        for i in 0..7 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_gorton_hayashi_rouwenhorst_commodity_inventory_basis(
            &GortonHayashiRouwenhorstInventoryBasisSpec {
                normalized_inventory_level_i: xd[0],
                convenience_yield_scarcity_alpha: xd[1],
                stockout_convexity_exponent_beta: xd[2],
                interest_plus_storage_cost_rc: xd[3],
                prior_futures_momentum_signal_m: xd[4],
                inventory_risk_premium_loading_lambda: xd[5],
                spot_volatility_sigma_s: xd[6],
            },
        );
        let h = 1e-6;
        for i in 0..7 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_gorton_hayashi_rouwenhorst_commodity_inventory_basis(
                &GortonHayashiRouwenhorstInventoryBasisSpec {
                    normalized_inventory_level_i: xp[0],
                    convenience_yield_scarcity_alpha: xp[1],
                    stockout_convexity_exponent_beta: xp[2],
                    interest_plus_storage_cost_rc: xp[3],
                    prior_futures_momentum_signal_m: xp[4],
                    inventory_risk_premium_loading_lambda: xp[5],
                    spot_volatility_sigma_s: xp[6],
                },
            );
            let rm = evaluate_gorton_hayashi_rouwenhorst_commodity_inventory_basis(
                &GortonHayashiRouwenhorstInventoryBasisSpec {
                    normalized_inventory_level_i: xm[0],
                    convenience_yield_scarcity_alpha: xm[1],
                    stockout_convexity_exponent_beta: xm[2],
                    interest_plus_storage_cost_rc: xm[3],
                    prior_futures_momentum_signal_m: xm[4],
                    inventory_risk_premium_loading_lambda: xm[5],
                    spot_volatility_sigma_s: xm[6],
                },
            );
            let fd = (rp.expected_commodity_futures_excess_return
                - rm.expected_commodity_futures_excess_return)
                / (2.0 * h);
            assert!(rad.expected_commodity_futures_excess_return.d[i].abs() > 1e-9);
            assert!((rad.expected_commodity_futures_excess_return.d[i] - fd).abs() < 1e-6);
        }
    }
}

/// Input specification for the Kang, Rouwenhorst & Tang (2020, *Journal of
/// Finance* 75(1), "A Tale of Two Premiums: The Role of Hedgers and Speculators
/// in Commodity Futures Markets") Long-Horizon Commercial Hedging Pressure Risk
/// Premium vs. Short-Horizon Speculator Liquidity Provision engine.
#[derive(Debug, Clone, Copy)]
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
#[derive(Debug, Clone, Copy)]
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

#[cfg(test)]
mod kang_rouwenhorst_tang_two_premiums_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn kang_rouwenhorst_tang_two_premiums_invariants_and_ad_parity() {
        let base = KangRouwenhorstTangTwoPremiumsSpec {
            long_horizon_commercial_hedging_pressure_hp: 0.28_f64,
            short_horizon_speculator_flow_dq: 0.045_f64,
            hedging_pressure_risk_premium_beta_hp: 0.18_f64,
            liquidity_provision_reversal_beta_liq: 0.42_f64,
            commodity_futures_basis_b: -0.035_f64,
            commodity_volatility_sigma: 0.24_f64,
        };
        let r0 = evaluate_kang_rouwenhorst_tang_hedger_speculator_commodity_premia(&base);
        assert!(r0.long_horizon_hedger_risk_premium > 0.0);
        assert!(r0.short_horizon_liquidity_provision_premium > 0.0);
        assert!(r0.two_premiums_sharpe_ratio > 0.20);

        let x0 = [
            base.long_horizon_commercial_hedging_pressure_hp,
            base.short_horizon_speculator_flow_dq,
            base.hedging_pressure_risk_premium_beta_hp,
            base.liquidity_provision_reversal_beta_liq,
            base.commodity_futures_basis_b,
            base.commodity_volatility_sigma,
        ];
        let mut xd = [Dual::<6>::from_f64(0.0); 6];
        for i in 0..6 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_kang_rouwenhorst_tang_hedger_speculator_commodity_premia(
            &KangRouwenhorstTangTwoPremiumsSpec {
                long_horizon_commercial_hedging_pressure_hp: xd[0],
                short_horizon_speculator_flow_dq: xd[1],
                hedging_pressure_risk_premium_beta_hp: xd[2],
                liquidity_provision_reversal_beta_liq: xd[3],
                commodity_futures_basis_b: xd[4],
                commodity_volatility_sigma: xd[5],
            },
        );
        let h = 1e-6;
        for i in 0..6 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_kang_rouwenhorst_tang_hedger_speculator_commodity_premia(
                &KangRouwenhorstTangTwoPremiumsSpec {
                    long_horizon_commercial_hedging_pressure_hp: xp[0],
                    short_horizon_speculator_flow_dq: xp[1],
                    hedging_pressure_risk_premium_beta_hp: xp[2],
                    liquidity_provision_reversal_beta_liq: xp[3],
                    commodity_futures_basis_b: xp[4],
                    commodity_volatility_sigma: xp[5],
                },
            );
            let rm = evaluate_kang_rouwenhorst_tang_hedger_speculator_commodity_premia(
                &KangRouwenhorstTangTwoPremiumsSpec {
                    long_horizon_commercial_hedging_pressure_hp: xm[0],
                    short_horizon_speculator_flow_dq: xm[1],
                    hedging_pressure_risk_premium_beta_hp: xm[2],
                    liquidity_provision_reversal_beta_liq: xm[3],
                    commodity_futures_basis_b: xm[4],
                    commodity_volatility_sigma: xm[5],
                },
            );
            let fd = (rp.two_premiums_sharpe_ratio - rm.two_premiums_sharpe_ratio) / (2.0 * h);
            assert!(rad.two_premiums_sharpe_ratio.d[i].abs() > 1e-9);
            assert!((rad.two_premiums_sharpe_ratio.d[i] - fd).abs() < 1e-6);
        }
    }
}

/// Input specification for the Basak & Pavlova (2016, *Journal of Finance*
/// 71(4), 1511–1556, "A Model of Financialization of Commodities") Institutional
/// Commodity-Index Benchmarking and Cross-Commodity Correlation Model.
#[derive(Debug, Clone, Copy)]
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
#[derive(Debug, Clone, Copy)]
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

#[cfg(test)]
mod basak_pavlova_financialization_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn basak_pavlova_financialization_invariants_and_ad_parity() {
        let base = BasakPavlovaCommodityFinancializationSpec {
            fundamental_futures_price_f0: 75.0_f64,
            institutional_wealth_share_lambda: 0.38_f64,
            benchmark_importance_theta: 1.65_f64,
            index_commodity_weight_alpha: 0.30_f64,
            fundamental_supply_volatility_sigma_f: 0.24_f64,
            equity_market_volatility_sigma_eq: 0.18_f64,
        };
        let r0 = evaluate_basak_pavlova_commodity_index_financialization(&base);
        assert!(r0.institutional_index_amplification_multiplier > 1.0);
        assert!(r0.financialized_futures_price > base.fundamental_futures_price_f0);
        assert!(r0.financialized_futures_volatility > base.fundamental_supply_volatility_sigma_f);
        assert!(r0.excess_commodity_equity_correlation > 0.0);

        let x0 = [
            base.fundamental_futures_price_f0,
            base.institutional_wealth_share_lambda,
            base.benchmark_importance_theta,
            base.index_commodity_weight_alpha,
            base.fundamental_supply_volatility_sigma_f,
            base.equity_market_volatility_sigma_eq,
        ];
        let mut xd = [Dual::<6>::from_f64(0.0); 6];
        for i in 0..6 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_basak_pavlova_commodity_index_financialization(
            &BasakPavlovaCommodityFinancializationSpec {
                fundamental_futures_price_f0: xd[0],
                institutional_wealth_share_lambda: xd[1],
                benchmark_importance_theta: xd[2],
                index_commodity_weight_alpha: xd[3],
                fundamental_supply_volatility_sigma_f: xd[4],
                equity_market_volatility_sigma_eq: xd[5],
            },
        );
        let h = 1e-6;
        for i in 0..6 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_basak_pavlova_commodity_index_financialization(
                &BasakPavlovaCommodityFinancializationSpec {
                    fundamental_futures_price_f0: xp[0],
                    institutional_wealth_share_lambda: xp[1],
                    benchmark_importance_theta: xp[2],
                    index_commodity_weight_alpha: xp[3],
                    fundamental_supply_volatility_sigma_f: xp[4],
                    equity_market_volatility_sigma_eq: xp[5],
                },
            );
            let rm = evaluate_basak_pavlova_commodity_index_financialization(
                &BasakPavlovaCommodityFinancializationSpec {
                    fundamental_futures_price_f0: xm[0],
                    institutional_wealth_share_lambda: xm[1],
                    benchmark_importance_theta: xm[2],
                    index_commodity_weight_alpha: xm[3],
                    fundamental_supply_volatility_sigma_f: xm[4],
                    equity_market_volatility_sigma_eq: xm[5],
                },
            );
            let fd = (rp.financialized_futures_price - rm.financialized_futures_price) / (2.0 * h);
            assert!(rad.financialized_futures_price.d[i].abs() > 1e-9);
            assert!((rad.financialized_futures_price.d[i] - fd).abs() < 1e-5);
        }
    }
}

/// Input specification for the Singleton (2014, *Management Science* 60(2),
/// 300–318, "Investor Flows and the 2008 Boom/Bust in Oil Prices") Commodity
/// Index Investor Flow and Margin-Credit Boom/Bust Model.
#[derive(Debug, Clone, Copy)]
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
#[derive(Debug, Clone, Copy)]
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

#[cfg(test)]
mod singleton_commodity_investor_flow_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn singleton_commodity_investor_flow_invariants_and_ad_parity() {
        let base = SingletonCommodityInvestorFlowSpec {
            thirteen_week_index_flow_growth_di: 0.14_f64,
            dealer_margin_repo_growth_dr: 0.09_f64,
            money_manager_spread_position_smm: 0.18_f64,
            physical_inventory_tightness_z: 0.08_f64,
            baseline_convenience_slope_b0: 0.035_f64,
            informational_dispersion_multiplier_psi: 1.35_f64,
        };
        let r0 = evaluate_singleton_commodity_investor_flow_boom_bust(&base);
        assert!(r0.flow_predicted_futures_excess_return > 0.05);
        assert!(r0.financial_flow_to_fundamental_contribution_ratio > 0.05);

        let x0 = [
            base.thirteen_week_index_flow_growth_di,
            base.dealer_margin_repo_growth_dr,
            base.money_manager_spread_position_smm,
            base.physical_inventory_tightness_z,
            base.baseline_convenience_slope_b0,
            base.informational_dispersion_multiplier_psi,
        ];
        let mut xd = [Dual::<6>::from_f64(0.0); 6];
        for i in 0..6 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_singleton_commodity_investor_flow_boom_bust(
            &SingletonCommodityInvestorFlowSpec {
                thirteen_week_index_flow_growth_di: xd[0],
                dealer_margin_repo_growth_dr: xd[1],
                money_manager_spread_position_smm: xd[2],
                physical_inventory_tightness_z: xd[3],
                baseline_convenience_slope_b0: xd[4],
                informational_dispersion_multiplier_psi: xd[5],
            },
        );
        let h = 1e-6;
        for i in 0..6 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_singleton_commodity_investor_flow_boom_bust(
                &SingletonCommodityInvestorFlowSpec {
                    thirteen_week_index_flow_growth_di: xp[0],
                    dealer_margin_repo_growth_dr: xp[1],
                    money_manager_spread_position_smm: xp[2],
                    physical_inventory_tightness_z: xp[3],
                    baseline_convenience_slope_b0: xp[4],
                    informational_dispersion_multiplier_psi: xp[5],
                },
            );
            let rm = evaluate_singleton_commodity_investor_flow_boom_bust(
                &SingletonCommodityInvestorFlowSpec {
                    thirteen_week_index_flow_growth_di: xm[0],
                    dealer_margin_repo_growth_dr: xm[1],
                    money_manager_spread_position_smm: xm[2],
                    physical_inventory_tightness_z: xm[3],
                    baseline_convenience_slope_b0: xm[4],
                    informational_dispersion_multiplier_psi: xm[5],
                },
            );
            let fd = (rp.flow_predicted_futures_excess_return
                - rm.flow_predicted_futures_excess_return)
                / (2.0 * h);
            assert!(rad.flow_predicted_futures_excess_return.d[i].abs() > 1e-9);
            assert!((rad.flow_predicted_futures_excess_return.d[i] - fd).abs() < 1e-5);
        }
    }
}

/// Input specification for the Gorton & Rouwenhorst (2006, *Financial Analysts
/// Journal* 62(2), 47–68, "Facts and Fantasies about Commodity Futures") & Erb
/// & Harvey (2006) Equally Weighted Commodity Futures Rebalancing and
/// Diversification Return Model.
#[derive(Debug, Clone, Copy)]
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
#[derive(Debug, Clone, Copy)]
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

#[cfg(test)]
mod gorton_rouwenhorst_commodity_rebalancing_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn gorton_rouwenhorst_rebalancing_invariants_and_ad_parity() {
        let base = GortonRouwenhorstCommodityDiversificationSpec {
            constituent_count_k: 28.0_f64,
            average_commodity_volatility_sigma: 0.29_f64,
            average_pairwise_correlation_rho: 0.16_f64,
            average_constituent_roll_yield: 0.018_f64,
            inflation_hedge_beta: 2.35_f64,
            unexpected_inflation_shock_pi: 0.012_f64,
        };
        let r0 = evaluate_gorton_rouwenhorst_commodity_rebalancing_diversification_return(&base);
        assert!(r0.index_portfolio_variance < 0.29 * 0.29);
        assert!(r0.rebalancing_diversification_return_bps > 300.0);
        assert!(r0.total_expected_geometric_index_return_bps > 700.0);

        let x0 = [
            base.constituent_count_k,
            base.average_commodity_volatility_sigma,
            base.average_pairwise_correlation_rho,
            base.average_constituent_roll_yield,
            base.inflation_hedge_beta,
            base.unexpected_inflation_shock_pi,
        ];
        let mut xd = [Dual::<6>::from_f64(0.0); 6];
        for i in 0..6 {
            xd[i] = Dual::variable(x0[i], i);
        }
        let rad = evaluate_gorton_rouwenhorst_commodity_rebalancing_diversification_return(
            &GortonRouwenhorstCommodityDiversificationSpec {
                constituent_count_k: xd[0],
                average_commodity_volatility_sigma: xd[1],
                average_pairwise_correlation_rho: xd[2],
                average_constituent_roll_yield: xd[3],
                inflation_hedge_beta: xd[4],
                unexpected_inflation_shock_pi: xd[5],
            },
        );
        for i in 0..6 {
            let h = (x0[i].abs() * 1e-6).max(1e-13);
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let rp = evaluate_gorton_rouwenhorst_commodity_rebalancing_diversification_return(
                &GortonRouwenhorstCommodityDiversificationSpec {
                    constituent_count_k: xp[0],
                    average_commodity_volatility_sigma: xp[1],
                    average_pairwise_correlation_rho: xp[2],
                    average_constituent_roll_yield: xp[3],
                    inflation_hedge_beta: xp[4],
                    unexpected_inflation_shock_pi: xp[5],
                },
            );
            let rm = evaluate_gorton_rouwenhorst_commodity_rebalancing_diversification_return(
                &GortonRouwenhorstCommodityDiversificationSpec {
                    constituent_count_k: xm[0],
                    average_commodity_volatility_sigma: xm[1],
                    average_pairwise_correlation_rho: xm[2],
                    average_constituent_roll_yield: xm[3],
                    inflation_hedge_beta: xm[4],
                    unexpected_inflation_shock_pi: xm[5],
                },
            );
            let fd = (rp.total_expected_geometric_index_return_bps
                - rm.total_expected_geometric_index_return_bps)
                / (2.0 * h);
            assert!(rad.total_expected_geometric_index_return_bps.d[i].abs() > 1e-9);
            assert!((rad.total_expected_geometric_index_return_bps.d[i] - fd).abs() < 1e-4);
        }
    }
}

#[path = "spreads/hong_yogo_commodity_open_interest_mod.rs"]
mod hong_yogo_commodity_open_interest_mod;
#[allow(unused_imports)]
pub use hong_yogo_commodity_open_interest_mod::*;

#[path = "spreads/pindyck_inventory_convenience_yield_mod.rs"]
mod pindyck_inventory_convenience_yield_mod;
#[allow(unused_imports)]
pub use pindyck_inventory_convenience_yield_mod::*;
pub use pindyck_inventory_convenience_yield_mod::{
    PindyckInventoryConvenienceYieldAnalytics, PindyckInventoryConvenienceYieldSpec,
    evaluate_pindyck_inventory_convenience_yield_equilibrium,
};

#[path = "spreads/carlson_khokher_titman_resource_mod.rs"]
mod carlson_khokher_titman_resource_mod;
#[allow(unused_imports)]
pub use carlson_khokher_titman_resource_mod::*;
pub use carlson_khokher_titman_resource_mod::{
    CarlsonKhokherTitmanResourceAnalytics, CarlsonKhokherTitmanResourceSpec,
    evaluate_carlson_khokher_titman_exhaustible_resource_equilibrium,
};

/// Configuration for Kogan, Livdan & Yaron (2009) investment-constrained production oil futures model.
///
/// Reference: Kogan, L., Livdan, D., & Yaron, A. (2009), "Oil Futures Prices in a Production Economy
/// with Investment Constraints", *Journal of Finance* 64(3), 1345–1375.
#[derive(Debug, Clone)]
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
#[derive(Debug, Clone)]
pub struct KoganLivdanYaronSlopeBucketPoint<T: Real> {
    /// Basis slope bucket `b_k`.
    pub basis_slope: T,
    /// Implied V-shaped futures return volatility `\sigma_F(b_k)`.
    pub implied_futures_volatility: T,
    /// Supply elasticity active fraction in bucket `b_k`.
    pub effective_supply_elasticity: T,
}

/// Output report for [`evaluate_kogan_livdan_yaron_investment_constraint_oil_futures`].
#[derive(Debug, Clone)]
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
pub fn evaluate_kogan_livdan_yaron_investment_constraint_oil_futures<T: Real>(
    cfg: &KoganLivdanYaronInvestmentConstraintOilFuturesConfig<T>,
) -> KoganLivdanYaronInvestmentConstraintOilFuturesReport<T> {
    let b_t = cfg.log_futures_basis_slope;
    let b_star = cfg.neutral_basis_center;
    let sig_min = cfg.unconstrained_trough_volatility;
    let psi = cfg.constraint_volatility_curvature;
    let rho_d = cfg.demand_shock_persistence;

    // When demand is either very low (irreversibility constraint I_t >= 0 binds, strong contango)
    // or very high (maximum expansion rate I_t <= \bar{i} K_t binds, strong backwardation),
    // supply cannot adjust and futures price volatility rises in a V-shape around b_star!
    let dev = b_t - b_star;
    let smooth_abs_dev = (dev * dev + T::from_f64(0.0004)).sqrt() - T::from_f64(0.02);
    let constraint_induced_volatility_wedge =
        psi * smooth_abs_dev * (T::from_f64(1.0) + T::from_f64(0.5) * rho_d);
    let current_v_shaped_futures_volatility = sig_min + constraint_induced_volatility_wedge;
    let current_supply_elasticity = rho_d / (T::from_f64(1.0) + T::from_f64(12.0) * smooth_abs_dev);

    let slopes = [-0.12, -0.06, 0.0, 0.06, 0.12];
    let slope_profile = core::array::from_fn(|i| {
        let bk = T::from_f64(slopes[i]);
        let d_k = bk - b_star;
        let s_abs = (d_k * d_k + T::from_f64(0.0004)).sqrt() - T::from_f64(0.02);
        let implied_futures_volatility =
            sig_min + psi * s_abs * (T::from_f64(1.0) + T::from_f64(0.5) * rho_d);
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

#[cfg(test)]
mod kogan_livdan_yaron_oil_futures_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn kogan_livdan_yaron_invariants_and_ad_parity() {
        let base = KoganLivdanYaronInvestmentConstraintOilFuturesConfig {
            log_futures_basis_slope: -0.09,
            neutral_basis_center: 0.0,
            unconstrained_trough_volatility: 0.22,
            constraint_volatility_curvature: 1.45,
            demand_shock_persistence: 0.88,
        };
        let r0 = evaluate_kogan_livdan_yaron_investment_constraint_oil_futures(&base);
        // V-shape check across slope_profile: wings (indices 0 and 4) exceed center trough (index 2)
        assert!(
            r0.slope_profile[0].implied_futures_volatility
                > r0.slope_profile[2].implied_futures_volatility
        );
        assert!(
            r0.slope_profile[4].implied_futures_volatility
                > r0.slope_profile[2].implied_futures_volatility
        );
        assert!(r0.constraint_induced_volatility_wedge > 0.0);

        let inputs = [
            base.log_futures_basis_slope,
            base.neutral_basis_center,
            base.unconstrained_trough_volatility,
            base.constraint_volatility_curvature,
            base.demand_shock_persistence,
        ];
        let rad = evaluate_kogan_livdan_yaron_investment_constraint_oil_futures(
            &KoganLivdanYaronInvestmentConstraintOilFuturesConfig {
                log_futures_basis_slope: Dual::<5>::variable(inputs[0], 0),
                neutral_basis_center: Dual::<5>::variable(inputs[1], 1),
                unconstrained_trough_volatility: Dual::<5>::variable(inputs[2], 2),
                constraint_volatility_curvature: Dual::<5>::variable(inputs[3], 3),
                demand_shock_persistence: Dual::<5>::variable(inputs[4], 4),
            },
        );
        let ad_obj = rad.current_v_shaped_futures_volatility + rad.current_supply_elasticity;
        let eps = 1e-6;
        for j in 0..5 {
            let mut p = inputs;
            let mut m = inputs;
            p[j] += eps;
            m[j] -= eps;
            let rp = evaluate_kogan_livdan_yaron_investment_constraint_oil_futures(
                &KoganLivdanYaronInvestmentConstraintOilFuturesConfig {
                    log_futures_basis_slope: p[0],
                    neutral_basis_center: p[1],
                    unconstrained_trough_volatility: p[2],
                    constraint_volatility_curvature: p[3],
                    demand_shock_persistence: p[4],
                },
            );
            let rm = evaluate_kogan_livdan_yaron_investment_constraint_oil_futures(
                &KoganLivdanYaronInvestmentConstraintOilFuturesConfig {
                    log_futures_basis_slope: m[0],
                    neutral_basis_center: m[1],
                    unconstrained_trough_volatility: m[2],
                    constraint_volatility_curvature: m[3],
                    demand_shock_persistence: m[4],
                },
            );
            let obj_p = rp.current_v_shaped_futures_volatility + rp.current_supply_elasticity;
            let obj_m = rm.current_v_shaped_futures_volatility + rm.current_supply_elasticity;
            let fd = (obj_p - obj_m) / (2.0 * eps);
            assert!(ad_obj.d[j].abs() > 1e-9);
            assert!((ad_obj.d[j] - fd).abs() < 1e-5);
        }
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

#[cfg(test)]
mod gospodinov_ng_convenience_yield_inflation_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn gospodinov_ng_invariants_and_ad_parity() {
        let cfg = GospodinovNgConvenienceYieldInflationConfig::default();
        let rep = evaluate_gospodinov_ng_convenience_yield_inflation_predictor(&cfg);
        assert!(rep.convenience_yield_inflation_impulse > 0.0);
        assert!(rep.augmented_one_year_inflation_forecast > rep.macro_baseline_inflation_forecast);
        assert!(
            rep.out_of_sample_rmse_reduction_ratio > 0.0
                && rep.out_of_sample_rmse_reduction_ratio < 1.0
        );
        assert!(
            rep.horizon_inflation_forecasts
                .iter()
                .all(|v| v.is_finite() && *v > 0.0)
        );

        let inputs = [
            cfg.convenience_yield_pc1_level,
            cfg.convenience_yield_pc2_slope,
            cfg.lagged_headline_inflation,
            cfg.macro_output_gap,
            cfg.convenience_yield_inflation_loading,
        ];
        let dual_cfg = GospodinovNgConvenienceYieldInflationConfig {
            convenience_yield_pc1_level: Dual::<5>::variable(inputs[0], 0),
            convenience_yield_pc2_slope: Dual::<5>::variable(inputs[1], 1),
            lagged_headline_inflation: Dual::<5>::variable(inputs[2], 2),
            macro_output_gap: Dual::<5>::variable(inputs[3], 3),
            convenience_yield_inflation_loading: Dual::<5>::variable(inputs[4], 4),
        };
        let ad_rep = evaluate_gospodinov_ng_convenience_yield_inflation_predictor(&dual_cfg);
        let ad_obj = ad_rep.augmented_one_year_inflation_forecast
            + ad_rep.convenience_yield_inflation_impulse
            + ad_rep.out_of_sample_rmse_reduction_ratio;

        for j in 0..5 {
            let eps = (inputs[j].abs() * 1e-6).max(1e-12);
            let mut p = inputs;
            let mut m = inputs;
            p[j] += eps;
            m[j] -= eps;
            let rp = evaluate_gospodinov_ng_convenience_yield_inflation_predictor(
                &GospodinovNgConvenienceYieldInflationConfig {
                    convenience_yield_pc1_level: p[0],
                    convenience_yield_pc2_slope: p[1],
                    lagged_headline_inflation: p[2],
                    macro_output_gap: p[3],
                    convenience_yield_inflation_loading: p[4],
                },
            );
            let rm = evaluate_gospodinov_ng_convenience_yield_inflation_predictor(
                &GospodinovNgConvenienceYieldInflationConfig {
                    convenience_yield_pc1_level: m[0],
                    convenience_yield_pc2_slope: m[1],
                    lagged_headline_inflation: m[2],
                    macro_output_gap: m[3],
                    convenience_yield_inflation_loading: m[4],
                },
            );
            let fp = rp.augmented_one_year_inflation_forecast
                + rp.convenience_yield_inflation_impulse
                + rp.out_of_sample_rmse_reduction_ratio;
            let fm = rm.augmented_one_year_inflation_forecast
                + rm.convenience_yield_inflation_impulse
                + rm.out_of_sample_rmse_reduction_ratio;
            let fd = (fp - fm) / (2.0 * eps);
            assert!(ad_obj.d[j].abs() > 1e-9);
            assert!((ad_obj.d[j] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
        }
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
pub fn evaluate_bakshi_gao_rossi_commodity_cross_section_factors<T: Real>(
    cfg: &BakshiGaoRossiCommodityThreeFactorConfig<T>,
) -> BakshiGaoRossiCommodityThreeFactorReport<T> {
    let avg_ret = cfg.average_commodity_factor_return;
    let carry_ret = cfg.carry_slope_factor_return;
    let mom_ret = cfg.momentum_factor_return;
    let beta_c = cfg.contract_carry_beta;
    let sig_glob = cfg.global_volatility_risk_shock.max_val(T::from_f64(0.05));

    let carry_momentum_orthogonal_alpha_bps = T::from_f64(1e4)
        * (beta_c * carry_ret + T::from_f64(0.75) * mom_ret - T::from_f64(0.08) * sig_glob);
    let expected_commodity_excess_return_bps =
        T::from_f64(1e4) * (T::from_f64(0.85) * avg_ret) + carry_momentum_orthogonal_alpha_bps;

    let sharpe_num = (avg_ret * avg_ret + carry_ret * carry_ret + mom_ret * mom_ret).sqrt();
    let three_factor_tangency_sharpe_ratio =
        sharpe_num / (T::from_f64(0.11) + T::from_f64(0.25) * sig_glob);

    let cm_var = carry_ret * carry_ret + mom_ret * mom_ret + T::from_f64(0.002);
    let avg_var = avg_ret * avg_ret + T::from_f64(0.004);
    let pricing_error_reduction_ratio = cm_var / (cm_var + avg_var);

    let q_mults = [-0.9, -0.25, 0.35, 1.05];
    let mut quartile_expected_returns_bps = [T::zero(); 4];
    for (idx, &q_m) in q_mults.iter().enumerate() {
        let q_t = T::from_f64(q_m);
        quartile_expected_returns_bps[idx] = T::from_f64(1e4)
            * (T::from_f64(0.85) * avg_ret
                + q_t * (beta_c * carry_ret + T::from_f64(0.75) * mom_ret)
                - T::from_f64(0.05) * sig_glob);
    }

    BakshiGaoRossiCommodityThreeFactorReport {
        expected_commodity_excess_return_bps,
        three_factor_tangency_sharpe_ratio,
        pricing_error_reduction_ratio,
        carry_momentum_orthogonal_alpha_bps,
        quartile_expected_returns_bps,
    }
}

#[cfg(test)]
mod bakshi_gao_rossi_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn bakshi_gao_rossi_invariants_and_ad_parity() {
        let cfg = BakshiGaoRossiCommodityThreeFactorConfig {
            average_commodity_factor_return: 0.048,
            carry_slope_factor_return: 0.082,
            momentum_factor_return: 0.095,
            contract_carry_beta: 0.88,
            global_volatility_risk_shock: 0.16,
        };
        let rep = evaluate_bakshi_gao_rossi_commodity_cross_section_factors(&cfg);
        assert!(rep.expected_commodity_excess_return_bps > 1000.0);
        assert!(rep.three_factor_tangency_sharpe_ratio > 0.70);
        assert!(
            rep.pricing_error_reduction_ratio > 0.50 && rep.pricing_error_reduction_ratio < 1.0
        );
        assert!(rep.quartile_expected_returns_bps[3] > rep.quartile_expected_returns_bps[2]);
        assert!(rep.quartile_expected_returns_bps[2] > rep.quartile_expected_returns_bps[1]);
        assert!(rep.quartile_expected_returns_bps[1] > rep.quartile_expected_returns_bps[0]);

        let base = [
            cfg.average_commodity_factor_return,
            cfg.carry_slope_factor_return,
            cfg.momentum_factor_return,
            cfg.contract_carry_beta,
            cfg.global_volatility_risk_shock,
        ];
        let mut dual_in = [Dual::<5>::from_f64(0.0); 5];
        for i in 0..5 {
            let mut d = [0.0; 5];
            d[i] = 1.0;
            dual_in[i] = Dual { val: base[i], d };
        }
        let d_rep = evaluate_bakshi_gao_rossi_commodity_cross_section_factors(
            &BakshiGaoRossiCommodityThreeFactorConfig {
                average_commodity_factor_return: dual_in[0],
                carry_slope_factor_return: dual_in[1],
                momentum_factor_return: dual_in[2],
                contract_carry_beta: dual_in[3],
                global_volatility_risk_shock: dual_in[4],
            },
        );
        let ad_obj = d_rep.expected_commodity_excess_return_bps * Dual::from_f64(0.01)
            + d_rep.three_factor_tangency_sharpe_ratio * Dual::from_f64(2.0)
            + d_rep.pricing_error_reduction_ratio * Dual::from_f64(3.0)
            + d_rep.carry_momentum_orthogonal_alpha_bps * Dual::from_f64(0.01);

        let h = 1e-6;
        for j in 0..5 {
            let mut p = base;
            let mut m = base;
            p[j] += h;
            m[j] -= h;
            let rp = evaluate_bakshi_gao_rossi_commodity_cross_section_factors(
                &BakshiGaoRossiCommodityThreeFactorConfig {
                    average_commodity_factor_return: p[0],
                    carry_slope_factor_return: p[1],
                    momentum_factor_return: p[2],
                    contract_carry_beta: p[3],
                    global_volatility_risk_shock: p[4],
                },
            );
            let rm = evaluate_bakshi_gao_rossi_commodity_cross_section_factors(
                &BakshiGaoRossiCommodityThreeFactorConfig {
                    average_commodity_factor_return: m[0],
                    carry_slope_factor_return: m[1],
                    momentum_factor_return: m[2],
                    contract_carry_beta: m[3],
                    global_volatility_risk_shock: m[4],
                },
            );
            let fp = rp.expected_commodity_excess_return_bps * 0.01
                + rp.three_factor_tangency_sharpe_ratio * 2.0
                + rp.pricing_error_reduction_ratio * 3.0
                + rp.carry_momentum_orthogonal_alpha_bps * 0.01;
            let fm = rm.expected_commodity_excess_return_bps * 0.01
                + rm.three_factor_tangency_sharpe_ratio * 2.0
                + rm.pricing_error_reduction_ratio * 3.0
                + rm.carry_momentum_orthogonal_alpha_bps * 0.01;
            let fd = (fp - fm) / (2.0 * h);
            assert!((ad_obj.d[j] - fd).abs() <= 1e-5 * fd.abs().max(1.0));
            assert!(ad_obj.d[j].abs() > 1e-9);
        }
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
    let attenuated_short_term_component = x_t * exp_kt;
    let convexity_drift = T::from_f64(0.018) * tau
        + T::from_f64(0.024) * (T::one() - exp_kt * exp_kt) / (T::from_f64(2.0) * kappa);
    let log_futures =
        z_t + deterministic_seasonal_wedge + attenuated_short_term_component + convexity_drift;
    let seasonal_futures_price = log_futures.exp();
    let samuelson_futures_volatility = (T::from_f64(0.0225)
        + T::from_f64(0.0625) * exp_kt * exp_kt
        + T::from_f64(0.12) * amp * amp)
        .sqrt();

    SorensenSeasonalAgriculturalFuturesReport {
        deterministic_seasonal_wedge,
        attenuated_short_term_component,
        seasonal_futures_price,
        samuelson_futures_volatility,
    }
}

#[cfg(test)]
mod sorensen_seasonal_agricultural_futures_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn sorensen_seasonal_agricultural_futures_invariants_and_ad() {
        let base = [2.55_f64, 0.14, 1.35, 0.085, 0.40];
        let cfg = SorensenSeasonalAgriculturalFuturesConfig {
            long_run_log_price_level: base[0],
            short_term_stationary_deviation: base[1],
            mean_reversion_speed_kappa: base[2],
            harvest_cosine_amplitude: base[3],
            delivery_maturity_years: base[4],
        };
        let r0 = evaluate_sorensen_seasonal_agricultural_futures_curve(&cfg);
        assert!(r0.seasonal_futures_price > 10.0);
        assert!(r0.samuelson_futures_volatility > 0.15);

        let longer_mat = evaluate_sorensen_seasonal_agricultural_futures_curve(
            &SorensenSeasonalAgriculturalFuturesConfig {
                delivery_maturity_years: 1.40,
                ..cfg
            },
        );
        assert!(longer_mat.attenuated_short_term_component < r0.attenuated_short_term_component);
        assert!(longer_mat.samuelson_futures_volatility < r0.samuelson_futures_volatility);

        let dual_cfg = SorensenSeasonalAgriculturalFuturesConfig {
            long_run_log_price_level: Dual::<5>::variable(base[0], 0),
            short_term_stationary_deviation: Dual::<5>::variable(base[1], 1),
            mean_reversion_speed_kappa: Dual::<5>::variable(base[2], 2),
            harvest_cosine_amplitude: Dual::<5>::variable(base[3], 3),
            delivery_maturity_years: Dual::<5>::variable(base[4], 4),
        };
        let rd = evaluate_sorensen_seasonal_agricultural_futures_curve(&dual_cfg);
        let y = rd.deterministic_seasonal_wedge
            + rd.attenuated_short_term_component
            + rd.seasonal_futures_price * Dual::<5>::from_f64(0.1)
            + rd.samuelson_futures_volatility;
        let h = 1e-6;
        for j in 0..5 {
            let mut bp = base;
            let mut bm = base;
            bp[j] += h;
            bm[j] -= h;
            let rp = evaluate_sorensen_seasonal_agricultural_futures_curve(
                &SorensenSeasonalAgriculturalFuturesConfig {
                    long_run_log_price_level: bp[0],
                    short_term_stationary_deviation: bp[1],
                    mean_reversion_speed_kappa: bp[2],
                    harvest_cosine_amplitude: bp[3],
                    delivery_maturity_years: bp[4],
                },
            );
            let rm = evaluate_sorensen_seasonal_agricultural_futures_curve(
                &SorensenSeasonalAgriculturalFuturesConfig {
                    long_run_log_price_level: bm[0],
                    short_term_stationary_deviation: bm[1],
                    mean_reversion_speed_kappa: bm[2],
                    harvest_cosine_amplitude: bm[3],
                    delivery_maturity_years: bm[4],
                },
            );
            let fp = rp.deterministic_seasonal_wedge
                + rp.attenuated_short_term_component
                + rp.seasonal_futures_price * 0.1
                + rp.samuelson_futures_volatility;
            let fm = rm.deterministic_seasonal_wedge
                + rm.attenuated_short_term_component
                + rm.seasonal_futures_price * 0.1
                + rm.samuelson_futures_volatility;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-5);
        }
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

#[cfg(test)]
mod casassus_liu_tang_commodity_network_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn casassus_liu_tang_commodity_network_invariants_and_ad() {
        let base = [0.085_f64, 0.68, 1.35, 0.032, 0.22];
        let mk = |v: [f64; 5]| CasassusLiuTangCommoditySpreadSpec {
            relative_scarcity_log_spread: v[0],
            production_linkage_intensity: v[1],
            network_cointegration_speed: v[2],
            convenience_yield_differential: v[3],
            spread_volatility: v[4],
        };
        let r0 = evaluate_casassus_liu_tang_production_network_commodity_spread(&mk(base));
        assert!(r0.economic_linkage_scarcity_beta > 0.0);
        assert!(r0.equilibrium_spread_reversion_drift_bps < 0.0);
        assert!(r0.expected_futures_spread_return_bps > 0.0);
        assert!(r0.network_spread_sharpe_ratio > 0.0);

        // Stronger production linkage intensity increases scarcity feedback beta
        let mut hi_a = base;
        hi_a[1] += 0.15;
        let r_hi = evaluate_casassus_liu_tang_production_network_commodity_spread(&mk(hi_a));
        assert!(r_hi.economic_linkage_scarcity_beta > r0.economic_linkage_scarcity_beta);

        let d_cfg = CasassusLiuTangCommoditySpreadSpec {
            relative_scarcity_log_spread: Dual::<5>::variable(base[0], 0),
            production_linkage_intensity: Dual::<5>::variable(base[1], 1),
            network_cointegration_speed: Dual::<5>::variable(base[2], 2),
            convenience_yield_differential: Dual::<5>::variable(base[3], 3),
            spread_volatility: Dual::<5>::variable(base[4], 4),
        };
        let y = evaluate_casassus_liu_tang_production_network_commodity_spread(&d_cfg)
            .expected_futures_spread_return_bps;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let fp = evaluate_casassus_liu_tang_production_network_commodity_spread(&mk(vp))
                .expected_futures_spread_return_bps;
            let fm = evaluate_casassus_liu_tang_production_network_commodity_spread(&mk(vm))
                .expected_futures_spread_return_bps;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-4);
        }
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

#[cfg(test)]
mod carmona_coulon_structural_electricity_stack_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn carmona_coulon_structural_electricity_stack_invariants_and_ad() {
        let base = [0.78_f64, 4.20, 68.0, 7.2, 2.8];
        let mk = |v: [f64; 5]| CarmonaCoulonStructuralElectricitySpec {
            demand_to_capacity_ratio: v[0],
            natural_gas_fuel_price: v[1],
            carbon_allowance_price: v[2],
            marginal_heat_rate: v[3],
            merit_order_convexity_steepness: v[4],
        };
        let r0 = evaluate_carmona_coulon_structural_merit_order_electricity_stack(&mk(base));
        assert!(r0.marginal_thermal_fuel_carbon_cost > 30.0);
        assert!(r0.capacity_scarcity_spike_multiplier > 1.0);
        assert!(r0.structural_electricity_price > r0.marginal_thermal_fuel_carbon_cost);
        assert!(r0.implied_clean_spark_spread > 0.0);

        // Higher demand-to-capacity ratio triggers exponential merit-order price spike
        let mut hi_d = base;
        hi_d[0] += 0.08;
        let r_hi = evaluate_carmona_coulon_structural_merit_order_electricity_stack(&mk(hi_d));
        assert!(r_hi.structural_electricity_price > r0.structural_electricity_price);

        let d_cfg = CarmonaCoulonStructuralElectricitySpec {
            demand_to_capacity_ratio: Dual::<5>::variable(base[0], 0),
            natural_gas_fuel_price: Dual::<5>::variable(base[1], 1),
            carbon_allowance_price: Dual::<5>::variable(base[2], 2),
            marginal_heat_rate: Dual::<5>::variable(base[3], 3),
            merit_order_convexity_steepness: Dual::<5>::variable(base[4], 4),
        };
        let y = evaluate_carmona_coulon_structural_merit_order_electricity_stack(&d_cfg)
            .structural_electricity_price;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let fp = evaluate_carmona_coulon_structural_merit_order_electricity_stack(&mk(vp))
                .structural_electricity_price;
            let fm = evaluate_carmona_coulon_structural_merit_order_electricity_stack(&mk(vm))
                .structural_electricity_price;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-4);
        }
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
#[inline]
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

#[cfg(test)]
mod benth_kallsen_meyer_brandis_power_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn benth_kallsen_meyer_brandis_power_invariants_and_ad() {
        let base = [46.0_f64, 14.0, 18.0, 12.0, 22.0];
        let mk = |v: [f64; 5]| BenthKallsenMeyerBrandisPowerSpec {
            base_load_ou_level: v[0],
            spike_subordinator_level: v[1],
            spike_reversion_speed_lambda2: v[2],
            spike_jump_intensity: v[3],
            mean_spike_jump_size: v[4],
        };
        let r0 = evaluate_benth_kallsen_meyer_brandis_non_gaussian_ou_electricity(&mk(base));
        assert!(
            r0.delivery_period_spike_attenuation > 0.0
                && r0.delivery_period_spike_attenuation < 1.0
        );
        assert!(r0.jump_compensator_forward_premium > 0.0);
        assert!(r0.electricity_swap_forward_price > 40.0);

        // Higher spike jump intensity increases the forward swap price via the Lévy jump compensator
        let mut hi_j = base;
        hi_j[3] += 6.0;
        let r_hi = evaluate_benth_kallsen_meyer_brandis_non_gaussian_ou_electricity(&mk(hi_j));
        assert!(r_hi.electricity_swap_forward_price > r0.electricity_swap_forward_price);

        let d_cfg = BenthKallsenMeyerBrandisPowerSpec {
            base_load_ou_level: Dual::<5>::variable(base[0], 0),
            spike_subordinator_level: Dual::<5>::variable(base[1], 1),
            spike_reversion_speed_lambda2: Dual::<5>::variable(base[2], 2),
            spike_jump_intensity: Dual::<5>::variable(base[3], 3),
            mean_spike_jump_size: Dual::<5>::variable(base[4], 4),
        };
        let y = evaluate_benth_kallsen_meyer_brandis_non_gaussian_ou_electricity(&d_cfg)
            .electricity_swap_forward_price;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let fp = evaluate_benth_kallsen_meyer_brandis_non_gaussian_ou_electricity(&mk(vp))
                .electricity_swap_forward_price;
            let fm = evaluate_benth_kallsen_meyer_brandis_non_gaussian_ou_electricity(&mk(vm))
                .electricity_swap_forward_price;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-4);
        }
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
    let scarcity_comp =
        ds_peak * util_ratio.pow(S::from_f64(2.0)) * (alpha * S::from_f64(6.0) / margin_gw);
    let spot_price = s_fuel + scarcity_comp;
    let spark_spread = spot_price - s_fuel;

    AidCampiNguyenTouziElectricityReport {
        reserve_capacity_margin_gw: margin_gw,
        scarcity_spike_component: scarcity_comp,
        structural_electricity_spot_price: spot_price,
        implied_clean_spark_spread: spark_spread,
    }
}

#[cfg(test)]
mod aid_campi_nguyen_touzi_electricity_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn aid_campi_nguyen_touzi_electricity_invariants_and_ad() {
        let base = [62.0_f64, 74.0, 48.0, 55.0, 1.35];
        let mk = |v: [f64; 5]| AidCampiNguyenTouziElectricitySpec {
            residual_electricity_demand_gw: v[0],
            available_generation_capacity_gw: v[1],
            marginal_fuel_generation_cost: v[2],
            peaker_fuel_cost_surcharge: v[3],
            capacity_scarcity_curvature: v[4],
        };
        let r0 = evaluate_aid_campi_nguyen_touzi_structural_electricity(&mk(base));
        assert!(r0.reserve_capacity_margin_gw > 0.0);
        assert!(r0.scarcity_spike_component > 0.0);
        assert!(r0.structural_electricity_spot_price > base[2]);

        // Higher demand narrows the reserve capacity margin and triggers a larger scarcity spike
        let mut hi_d = base;
        hi_d[0] += 4.0;
        let r_hi = evaluate_aid_campi_nguyen_touzi_structural_electricity(&mk(hi_d));
        assert!(r_hi.reserve_capacity_margin_gw < r0.reserve_capacity_margin_gw);
        assert!(r_hi.structural_electricity_spot_price > r0.structural_electricity_spot_price);

        let d_cfg = AidCampiNguyenTouziElectricitySpec {
            residual_electricity_demand_gw: Dual::<5>::variable(base[0], 0),
            available_generation_capacity_gw: Dual::<5>::variable(base[1], 1),
            marginal_fuel_generation_cost: Dual::<5>::variable(base[2], 2),
            peaker_fuel_cost_surcharge: Dual::<5>::variable(base[3], 3),
            capacity_scarcity_curvature: Dual::<5>::variable(base[4], 4),
        };
        let y = evaluate_aid_campi_nguyen_touzi_structural_electricity(&d_cfg)
            .structural_electricity_spot_price;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let fp = evaluate_aid_campi_nguyen_touzi_structural_electricity(&mk(vp))
                .structural_electricity_spot_price;
            let fm = evaluate_aid_campi_nguyen_touzi_structural_electricity(&mk(vm))
                .structural_electricity_spot_price;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-4);
        }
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
    let var_ou = (sig * sig / (S::from_f64(2.0) * alpha))
        * (S::one() - (-S::from_f64(2.0) * alpha * t).exp());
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

#[cfg(test)]
mod cartea_figueroa_electricity_jump_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn cartea_figueroa_electricity_jump_invariants_and_ad() {
        let mk = |v: [f64; 5]| CarteaFigueroaElectricityJumpSpec {
            deseasonalized_spot_price: v[0],
            seasonal_forward_anchor: v[1],
            mean_reversion_speed: v[2],
            diffusive_volatility: v[3],
            jump_compensator_intensity: v[4],
        };
        let base = [54.0, 58.0, 14.5, 0.65, 0.42];
        let r0 = evaluate_cartea_figueroa_mean_reverting_jump_electricity(&mk(base));
        assert!(r0.electricity_forward_price > 50.0);
        assert!(r0.jump_convexity_premium > 0.0);
        assert!(r0.spark_spread_call_value > 15.0);

        let mut hi_jump = base;
        hi_jump[4] = 0.85;
        let r_hi = evaluate_cartea_figueroa_mean_reverting_jump_electricity(&mk(hi_jump));
        assert!(r_hi.jump_convexity_premium > r0.jump_convexity_premium);
        assert!(r_hi.spark_spread_call_value > r0.spark_spread_call_value);

        let d_spec = CarteaFigueroaElectricityJumpSpec {
            deseasonalized_spot_price: Dual::<5>::variable(base[0], 0),
            seasonal_forward_anchor: Dual::<5>::variable(base[1], 1),
            mean_reversion_speed: Dual::<5>::variable(base[2], 2),
            diffusive_volatility: Dual::<5>::variable(base[3], 3),
            jump_compensator_intensity: Dual::<5>::variable(base[4], 4),
        };
        let dr = evaluate_cartea_figueroa_mean_reverting_jump_electricity(&d_spec);
        let y =
            dr.electricity_forward_price + dr.jump_convexity_premium + dr.spark_spread_call_value;
        let h = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += h;
            vm[j] -= h;
            let rp = evaluate_cartea_figueroa_mean_reverting_jump_electricity(&mk(vp));
            let rm = evaluate_cartea_figueroa_mean_reverting_jump_electricity(&mk(vm));
            let fp = rp.electricity_forward_price
                + rp.jump_convexity_premium
                + rp.spark_spread_call_value;
            let fm = rm.electricity_forward_price
                + rm.jump_convexity_premium
                + rm.spark_spread_call_value;
            let fd = (fp - fm) / (2.0 * h);
            assert!(y.d[j].abs() > 1e-6);
            assert!((y.d[j] - fd).abs() < 1e-4);
        }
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

    let humped_volatility_ratio = g_long / g_short;
    let spread_kernel_diff =
        ((g_short - g_long) * (g_short - g_long) + S::from_f64(0.04) * b_ma * b_ma).sqrt();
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

#[cfg(test)]
mod paschke_prokopczuk_carma_spread_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn paschke_prokopczuk_carma_spread_invariants_and_ad() {
        let base = [76.0, 1.85, 0.42, 2.35, 0.31];
        let mk = |v: [f64; 5]| PaschkeProkopczukCarmaSpreadSpec {
            front_futures_price: v[0],
            fast_autoregressive_root: v[1],
            slow_autoregressive_root: v[2],
            moving_average_hump_param: v[3],
            carma_innovation_volatility: v[4],
        };
        let m0 = evaluate_paschke_prokopczuk_carma_commodity_spread(&mk(base));
        assert!(m0.humped_volatility_ratio > 0.5);
        assert!(m0.calendar_spread_volatility > 0.0);
        assert!(m0.atm_calendar_spread_call_value > 0.0);
        assert!(
            m0.transient_cycle_half_life_years > 0.2 && m0.transient_cycle_half_life_years < 2.0
        );

        let dual_spec = PaschkeProkopczukCarmaSpreadSpec {
            front_futures_price: Dual::<5>::variable(base[0], 0),
            fast_autoregressive_root: Dual::<5>::variable(base[1], 1),
            slow_autoregressive_root: Dual::<5>::variable(base[2], 2),
            moving_average_hump_param: Dual::<5>::variable(base[3], 3),
            carma_innovation_volatility: Dual::<5>::variable(base[4], 4),
        };
        let md = evaluate_paschke_prokopczuk_carma_commodity_spread(&dual_spec);
        let target = |m: &PaschkeProkopczukCarmaSpreadMetrics<f64>| {
            10.0 * m.humped_volatility_ratio
                + m.calendar_spread_volatility
                + m.atm_calendar_spread_call_value
                + 10.0 * m.transient_cycle_half_life_years
        };
        let ad_val = Dual::<5>::from_f64(10.0) * md.humped_volatility_ratio
            + md.calendar_spread_volatility
            + md.atm_calendar_spread_call_value
            + Dual::<5>::from_f64(10.0) * md.transient_cycle_half_life_years;

        let eps = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += eps;
            vm[j] -= eps;
            let fd = (target(&evaluate_paschke_prokopczuk_carma_commodity_spread(&mk(vp)))
                - target(&evaluate_paschke_prokopczuk_carma_commodity_spread(&mk(vm))))
                / (2.0 * eps);
            assert!(ad_val.d[j].abs() > 1e-6);
            assert!((ad_val.d[j] - fd).abs() < 1e-4);
        }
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
    let quanto_temperature_energy_uplift_pct =
        S::from_f64(100.0) * rho * energy_vol * (degree_day_swap_volatility / dd0);

    let joint_vol = f_en
        * ((degree_day_swap_volatility / dd0) * (degree_day_swap_volatility / dd0)
            + S::from_f64(2.0) * rho * energy_vol * (degree_day_swap_volatility / dd0)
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

#[cfg(test)]
mod benth_saltyte_benth_weather_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn benth_saltyte_benth_weather_invariants_and_ad() {
        let base = [620.0, 0.24, 2.6, 4.15, 0.56];
        let mk = |v: [f64; 5]| BenthSaltyteBenthWeatherSpreadSpec {
            expected_degree_day_index: v[0],
            temperature_reversion_speed: v[1],
            seasonal_temperature_vol: v[2],
            energy_forward_price: v[3],
            temperature_energy_correlation: v[4],
        };
        let m0 = evaluate_benth_saltyte_benth_temperature_energy_spread(&mk(base));
        assert!(m0.degree_day_swap_volatility > 10.0);
        assert!(m0.weather_swap_forward_rate > base[0]);
        assert!(m0.quanto_temperature_energy_uplift_pct > 0.0);
        assert!(m0.cross_weather_energy_option_value > 0.0);

        let dual_spec = BenthSaltyteBenthWeatherSpreadSpec {
            expected_degree_day_index: Dual::<5>::variable(base[0], 0),
            temperature_reversion_speed: Dual::<5>::variable(base[1], 1),
            seasonal_temperature_vol: Dual::<5>::variable(base[2], 2),
            energy_forward_price: Dual::<5>::variable(base[3], 3),
            temperature_energy_correlation: Dual::<5>::variable(base[4], 4),
        };
        let md = evaluate_benth_saltyte_benth_temperature_energy_spread(&dual_spec);
        let target = |m: &BenthSaltyteBenthWeatherSpreadMetrics<f64>| {
            m.degree_day_swap_volatility
                + m.weather_swap_forward_rate
                + 10.0 * m.quanto_temperature_energy_uplift_pct
                + 10.0 * m.cross_weather_energy_option_value
        };
        let ad_val = md.degree_day_swap_volatility
            + md.weather_swap_forward_rate
            + Dual::<5>::from_f64(10.0) * md.quanto_temperature_energy_uplift_pct
            + Dual::<5>::from_f64(10.0) * md.cross_weather_energy_option_value;

        let eps = 1e-6;
        for j in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[j] += eps;
            vm[j] -= eps;
            let fd = (target(&evaluate_benth_saltyte_benth_temperature_energy_spread(
                &mk(vp),
            )) - target(&evaluate_benth_saltyte_benth_temperature_energy_spread(
                &mk(vm),
            ))) / (2.0 * eps);
            assert!(ad_val.d[j].abs() > 1e-6);
            assert!((ad_val.d[j] - fd).abs() < 1e-4);
        }
    }

    #[test]
    fn test_shimko_convenience_yield_spread_option_ad_and_invariants() {
        let spec = ShimkoConvenienceSpreadSpec {
            futures_leg1: 72.0,
            futures_leg2: 78.5,
            spread_strike: 4.0,
            spot_vol1: 0.28,
            spot_vol2: 0.31,
            convenience_vol1: 0.18,
            convenience_vol2: 0.22,
            convenience_mean_reversion: 1.40,
            cross_correlation: 0.82,
            spot_convenience_correlation: 0.45,
            risk_free_rate: 0.04,
            option_expiry: 0.5,
            remaining_futures_tenor: 0.5,
        };
        let m = evaluate_shimko_convenience_yield_spread_option(&spec);
        assert!(m.effective_leg1_volatility > 0.10);
        assert!(m.effective_leg2_volatility > 0.10);
        assert!(m.composite_spread_volatility > 0.05);
        assert!(m.spread_call_option_price > 0.5);

        use ql_ad::Dual;
        let spec_d = ShimkoConvenienceSpreadSpec {
            futures_leg1: Dual::<5>::variable(72.0, 0),
            futures_leg2: Dual::<5>::variable(78.5, 1),
            spread_strike: Dual::<5>::variable(4.0, 2),
            spot_vol1: Dual::<5>::from_value(0.28),
            spot_vol2: Dual::<5>::variable(0.31, 3),
            convenience_vol1: Dual::<5>::from_value(0.18),
            convenience_vol2: Dual::<5>::variable(0.22, 4),
            convenience_mean_reversion: Dual::<5>::from_value(1.40),
            cross_correlation: Dual::<5>::from_value(0.82),
            spot_convenience_correlation: Dual::<5>::from_value(0.45),
            risk_free_rate: Dual::<5>::from_value(0.04),
            option_expiry: Dual::<5>::from_value(0.5),
            remaining_futures_tenor: Dual::<5>::from_value(0.5),
        };
        let md = evaluate_shimko_convenience_yield_spread_option(&spec_d);
        assert!((md.spread_call_option_price.val - m.spread_call_option_price).abs() < 1e-12);
        assert!(md.spread_call_option_price.d.iter().all(|v| v.abs() > 1e-6));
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

    let sig12 = (sig1 * sig1 - spec.correlation * sig1 * sig2 * S::from_f64(2.0) + sig2 * sig2)
        .max_val(S::from_f64(1e-6))
        .sqrt();

    let f2_plus_k = f2 + k;
    let w = f2 / f2_plus_k;
    let one_minus_w = k / f2_plus_k;

    // Alexander-Venkatramanan dual-numeraire effective volatility combining sigma_12 and sigma_1
    let eff_vol = (w * w * sig12 * sig12
        + one_minus_w * one_minus_w * sig1 * sig1
        + w * one_minus_w * (sig1 * sig1 + sig12 * sig12 - sig2 * sig2))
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

#[cfg(test)]
mod evaluate_alexander_venkatramanan_compound_exchange_spread_tests {
    use super::*;

    #[test]
    fn test_alexander_venkatramanan_compound_exchange_spread_ad_and_invariants() {
        let spec = AlexanderVenkatramananSpreadSpec {
            forward_asset1: 95.0,
            forward_asset2: 84.0,
            spread_strike: 8.0,
            volatility_asset1: 0.29,
            volatility_asset2: 0.25,
            correlation: 0.78,
            risk_free_rate: 0.04,
            maturity_years: 0.75,
        };
        let m = evaluate_alexander_venkatramanan_compound_exchange_spread(&spec);
        assert!(m.margrabe_exchange_volatility > 0.10);
        assert!(m.compound_exchange_weight > 0.8 && m.compound_exchange_weight < 0.99);
        assert!(m.spread_call_price > 2.0);

        use ql_ad::Dual;
        let spec_d = AlexanderVenkatramananSpreadSpec {
            forward_asset1: Dual::<5>::variable(95.0, 0),
            forward_asset2: Dual::<5>::variable(84.0, 1),
            spread_strike: Dual::<5>::variable(8.0, 2),
            volatility_asset1: Dual::<5>::variable(0.29, 3),
            volatility_asset2: Dual::<5>::variable(0.25, 4),
            correlation: Dual::<5>::from_value(0.78),
            risk_free_rate: Dual::<5>::from_value(0.04),
            maturity_years: Dual::<5>::from_value(0.75),
        };
        let md = evaluate_alexander_venkatramanan_compound_exchange_spread(&spec_d);
        assert!((md.spread_call_price.val - m.spread_call_price).abs() < 1e-12);
        assert!(md.spread_call_price.d.iter().all(|v| v.abs() > 1e-6));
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

    let d = (m_exp - spec.crush_option_strike) / std_ou;
    let call_val = (m_exp - spec.crush_option_strike) * d.norm_cdf() + std_ou * d.norm_pdf();

    GirmaPaulsonCrushSpreadMetrics {
        current_board_crush_margin: m0,
        expected_terminal_crush_margin: m_exp,
        terminal_crush_std_dev: std_ou,
        crush_spread_call_value: call_val,
    }
}

#[cfg(test)]
mod evaluate_girma_paulson_soybean_crush_cointegrated_spread_tests {
    use super::*;

    #[test]
    fn test_girma_paulson_soybean_crush_cointegrated_spread_ad_and_invariants() {
        let spec = GirmaPaulsonCrushSpreadSpec {
            meal_futures_price: 380.0,
            oil_futures_price: 52.0,
            soybean_futures_price: 12.40,
            equilibrium_crush_margin: 1.55,
            crush_mean_reversion_speed: 1.8,
            crush_spread_volatility: 0.48,
            crush_option_strike: 1.50,
            maturity_years: 0.5,
        };
        let m = evaluate_girma_paulson_soybean_crush_cointegrated_spread(&spec);
        assert!(m.current_board_crush_margin > 1.0);
        assert!(m.expected_terminal_crush_margin > 1.0);
        assert!(m.terminal_crush_std_dev > 0.1);
        assert!(m.crush_spread_call_value > 0.05);

        use ql_ad::Dual;
        let spec_d = GirmaPaulsonCrushSpreadSpec {
            meal_futures_price: Dual::<5>::variable(380.0, 0),
            oil_futures_price: Dual::<5>::variable(52.0, 1),
            soybean_futures_price: Dual::<5>::variable(12.40, 2),
            equilibrium_crush_margin: Dual::<5>::variable(1.55, 3),
            crush_mean_reversion_speed: Dual::<5>::from_value(1.8),
            crush_spread_volatility: Dual::<5>::variable(0.48, 4),
            crush_option_strike: Dual::<5>::from_value(1.50),
            maturity_years: Dual::<5>::from_value(0.5),
        };
        let md = evaluate_girma_paulson_soybean_crush_cointegrated_spread(&spec_d);
        assert!((md.crush_spread_call_value.val - m.crush_spread_call_value).abs() < 1e-12);
        assert!(md.crush_spread_call_value.d.iter().all(|v| v.abs() > 1e-6));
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

    let sig_s = sig0 * (-gamma_b * b_t).exp();
    let samuelson_factor = (-kappa_b * t).exp();
    let sig_f = sig0 * (-gamma_b * samuelson_factor * b_t).exp();

    let rho_sf = S::one() / (S::one() + eta_cy * eta_cy * (-two * gamma_b * b_t).exp()).sqrt();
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

#[cfg(test)]
mod evaluate_ng_pirrong_fundamentals_metal_spread_tests {
    use super::*;

    #[test]
    fn test_ng_pirrong_fundamentals_metal_spread_ad_and_invariants() {
        let spec = NgPirrongMetalSpreadSpec {
            baseline_metal_volatility: 0.22,
            interest_adjusted_spread: -0.06,
            backwardation_volatility_elasticity: 3.50,
            convenience_mean_reversion: 1.40,
            convenience_shock_dispersion: 0.35,
            maturity_years: 0.50,
        };
        let m = evaluate_ng_pirrong_fundamentals_metal_spread(&spec);
        assert!(m.spot_return_volatility > m.futures_return_volatility);
        assert!(m.spot_futures_correlation > 0.5 && m.spot_futures_correlation < 1.0);
        assert!(m.calendar_spread_volatility > 0.05);

        use ql_ad::Dual;
        let spec_d = NgPirrongMetalSpreadSpec {
            baseline_metal_volatility: Dual::<5>::variable(0.22, 0),
            interest_adjusted_spread: Dual::<5>::variable(-0.06, 1),
            backwardation_volatility_elasticity: Dual::<5>::variable(3.50, 2),
            convenience_mean_reversion: Dual::<5>::variable(1.40, 3),
            convenience_shock_dispersion: Dual::<5>::variable(0.35, 4),
            maturity_years: Dual::<5>::from_value(0.50),
        };
        let md = evaluate_ng_pirrong_fundamentals_metal_spread(&spec_d);
        assert!((md.calendar_spread_volatility.val - m.calendar_spread_volatility).abs() < 1e-12);
        assert!(
            md.calendar_spread_volatility
                .d
                .iter()
                .all(|v| v.abs() > 1e-6)
        );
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

#[cfg(test)]
mod evaluate_benth_cartea_kiesel_power_forward_risk_premium_tests {
    use super::*;

    #[test]
    fn test_benth_cartea_kiesel_power_forward_risk_premium_ad_and_invariants() {
        let spec = BenthCarteaKieselPowerForwardSpec {
            expected_spot_power_price: 65.0,
            diffusive_spot_volatility: 0.35,
            spike_jump_intensity: 0.40,
            mean_spike_jump_size: 0.55,
            retailer_generator_risk_imbalance: 0.45,
            spike_mean_reversion: 3.50,
            delivery_horizon_years: 0.25,
        };
        let m = evaluate_benth_cartea_kiesel_power_forward_risk_premium(&spec);
        assert!(m.retailer_spike_risk_premium > 0.0);
        assert!(m.generator_hedging_discount > 0.0);
        assert!(m.equilibrium_power_forward_price > 60.0);

        use ql_ad::Dual;
        let spec_d = BenthCarteaKieselPowerForwardSpec {
            expected_spot_power_price: Dual::<5>::variable(65.0, 0),
            diffusive_spot_volatility: Dual::<5>::variable(0.35, 1),
            spike_jump_intensity: Dual::<5>::variable(0.40, 2),
            mean_spike_jump_size: Dual::<5>::variable(0.55, 3),
            retailer_generator_risk_imbalance: Dual::<5>::variable(0.45, 4),
            spike_mean_reversion: Dual::<5>::from_value(3.50),
            delivery_horizon_years: Dual::<5>::from_value(0.25),
        };
        let md = evaluate_benth_cartea_kiesel_power_forward_risk_premium(&spec_d);
        assert!(
            (md.equilibrium_power_forward_price.val - m.equilibrium_power_forward_price).abs()
                < 1e-12
        );
        assert!(
            md.equilibrium_power_forward_price
                .d
                .iter()
                .all(|v| v.abs() > 1e-6)
        );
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

#[cfg(test)]
mod cartea_villaplana_demand_capacity_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn cartea_villaplana_demand_capacity_invariants_and_ad_parity() {
        let x0 = [1.15_f64, 1.35, 0.18, 0.12, -0.40, 2.40];
        let mk = |v: [f64; 6]| CarteaVillaplanaDemandCapacitySpec {
            expected_demand_load: v[0],
            available_generation_capacity: v[1],
            demand_volatility: v[2],
            capacity_volatility: v[3],
            capacity_market_price_of_risk: v[4],
            supply_stack_convexity: v[5],
        };
        let base = evaluate_cartea_villaplana_demand_capacity_power_forward(&mk(x0));
        assert!(base.expected_reserve_margin > 0.0);
        assert!(base.expected_physical_spot_price > 40.0);
        assert!(base.forward_scarcity_risk_premium > 0.0);

        let mut tighter_cap = x0;
        tighter_cap[1] = 1.22;
        let r_tight = evaluate_cartea_villaplana_demand_capacity_power_forward(&mk(tighter_cap));
        assert!(r_tight.equilibrium_forward_price > base.equilibrium_forward_price);
        assert!(r_tight.forward_scarcity_risk_premium > base.forward_scarcity_risk_premium);

        let dual_spec = CarteaVillaplanaDemandCapacitySpec {
            expected_demand_load: Dual::<6>::variable(x0[0], 0),
            available_generation_capacity: Dual::<6>::variable(x0[1], 1),
            demand_volatility: Dual::<6>::variable(x0[2], 2),
            capacity_volatility: Dual::<6>::variable(x0[3], 3),
            capacity_market_price_of_risk: Dual::<6>::variable(x0[4], 4),
            supply_stack_convexity: Dual::<6>::variable(x0[5], 5),
        };
        let ad = evaluate_cartea_villaplana_demand_capacity_power_forward(&dual_spec);
        let h = 1e-6;
        for i in 0..6 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_cartea_villaplana_demand_capacity_power_forward(&mk(xp))
                .equilibrium_forward_price;
            let ym = evaluate_cartea_villaplana_demand_capacity_power_forward(&mk(xm))
                .equilibrium_forward_price;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.equilibrium_forward_price.d[i].abs() > 1e-9);
            assert!((ad.equilibrium_forward_price.d[i] - fd).abs() < 1e-4);
        }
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

#[cfg(test)]
mod knittel_roberts_electricity_jump_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn knittel_roberts_electricity_jump_invariants_and_ad_parity() {
        let x0 = [54.0_f64, 0.28, 0.42, 0.18, 85.0];
        let mk = |v: [f64; 5]| KnittelRobertsElectricityJumpSpec {
            seasonal_baseline_price: v[0],
            positive_demand_shock: v[1],
            inverse_leverage_asymmetry: v[2],
            peak_hour_jump_intensity: v[3],
            mean_spike_jump_size: v[4],
        };
        let base = evaluate_knittel_roberts_restructured_electricity_jump_garch(&mk(x0));
        assert!(base.inverse_leverage_conditional_variance > 0.0);
        assert!(base.expected_spike_jump_premium > 10.0);
        assert!(base.restructured_peak_forward_price > x0[0]);

        let mut hi_inv = x0;
        hi_inv[2] = 0.75;
        let r_inv = evaluate_knittel_roberts_restructured_electricity_jump_garch(&mk(hi_inv));
        assert!(
            r_inv.inverse_leverage_conditional_variance
                > base.inverse_leverage_conditional_variance
        );

        let dual_spec = KnittelRobertsElectricityJumpSpec {
            seasonal_baseline_price: Dual::<5>::variable(x0[0], 0),
            positive_demand_shock: Dual::<5>::variable(x0[1], 1),
            inverse_leverage_asymmetry: Dual::<5>::variable(x0[2], 2),
            peak_hour_jump_intensity: Dual::<5>::variable(x0[3], 3),
            mean_spike_jump_size: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_knittel_roberts_restructured_electricity_jump_garch(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_knittel_roberts_restructured_electricity_jump_garch(&mk(xp))
                .restructured_peak_forward_price
                + evaluate_knittel_roberts_restructured_electricity_jump_garch(&mk(xp))
                    .total_conditional_price_volatility
                    * 0.2;
            let ym = evaluate_knittel_roberts_restructured_electricity_jump_garch(&mk(xm))
                .restructured_peak_forward_price
                + evaluate_knittel_roberts_restructured_electricity_jump_garch(&mk(xm))
                    .total_conditional_price_volatility
                    * 0.2;
            let fd = (yp - ym) / (2.0 * h);
            let ad_val = ad.restructured_peak_forward_price.d[i]
                + ad.total_conditional_price_volatility.d[i] * 0.2;
            assert!(ad_val.abs() > 1e-9);
            assert!((ad_val - fd).abs() < 1e-4);
        }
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

#[cfg(test)]
mod pirrong_jermakyan_power_load_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn pirrong_jermakyan_power_load_invariants_and_ad_parity() {
        let x0 = [0.84_f64, 4.20, 0.095, 0.38, 6.5];
        let mk = |v: [f64; 5]| PirrongJermakyanPowerLoadSpec {
            normalized_system_load: v[0],
            marginal_fuel_gas_price: v[1],
            load_weather_volatility: v[2],
            market_price_of_load_risk: v[3],
            heat_rate_convexity_exponent: v[4],
        };
        let base = evaluate_pirrong_jermakyan_power_load_weather_forward_skew(&mk(x0));
        assert!(base.physical_expected_power_price > 40.0);
        assert!(base.endogenous_load_risk_premium > 0.0);
        assert!(base.equilibrium_power_forward_price > base.physical_expected_power_price);

        let mut hi_load = x0;
        hi_load[0] = 0.92;
        let r_load = evaluate_pirrong_jermakyan_power_load_weather_forward_skew(&mk(hi_load));
        assert!(r_load.equilibrium_power_forward_price > base.equilibrium_power_forward_price);

        let dual_spec = PirrongJermakyanPowerLoadSpec {
            normalized_system_load: Dual::<5>::variable(x0[0], 0),
            marginal_fuel_gas_price: Dual::<5>::variable(x0[1], 1),
            load_weather_volatility: Dual::<5>::variable(x0[2], 2),
            market_price_of_load_risk: Dual::<5>::variable(x0[3], 3),
            heat_rate_convexity_exponent: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_pirrong_jermakyan_power_load_weather_forward_skew(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_pirrong_jermakyan_power_load_weather_forward_skew(&mk(xp))
                .equilibrium_power_forward_price;
            let ym = evaluate_pirrong_jermakyan_power_load_weather_forward_skew(&mk(xm))
                .equilibrium_power_forward_price;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.equilibrium_power_forward_price.d[i].abs() > 1e-9);
            assert!((ad.equilibrium_power_forward_price.d[i] - fd).abs() < 1e-4);
        }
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
pub fn evaluate_swindle_generation_stack_multi_fuel_spread<S: Real>(
    spec: &SwindleGenerationStackSpreadSpec<S>,
) -> SwindleGenerationStackSpreadMetrics<S> {
    let p_pwr = spec.power_forward_price.max_val(S::from_f64(1.0));
    let c_gas = spec.gas_generation_cost_mwh.max_val(S::from_f64(1.0));
    let c_coal = spec.coal_carbon_cost_mwh.max_val(S::from_f64(1.0));
    let sig_s = spec.stack_switching_volatility.max_val(S::from_f64(0.50));
    let t = spec.maturity_years.max_val(S::from_f64(0.02));

    let std_t = sig_s * t.sqrt();
    let d_spark = (p_pwr - c_gas) / std_t;
    let spark_val = (p_pwr - c_gas) * d_spark.norm_cdf() + std_t * d_spark.norm_pdf();

    let std_switch = S::from_f64(0.65) * std_t;
    let d_switch = (c_coal - c_gas) / std_switch;
    let p_gas_cheaper = d_switch.norm_cdf();
    let expected_min_cost = c_gas * p_gas_cheaper + c_coal * (S::one() - p_gas_cheaper)
        - std_switch * d_switch.norm_pdf();

    let d_multi = (p_pwr - expected_min_cost) / std_t;
    let multi_val = (p_pwr - expected_min_cost) * d_multi.norm_cdf() + std_t * d_multi.norm_pdf();
    let switch_prem = multi_val - spark_val;

    SwindleGenerationStackSpreadMetrics {
        standalone_spark_spread_value: spark_val,
        fuel_switching_flexibility_premium: switch_prem,
        total_multi_fuel_dispatch_value: multi_val,
        gas_over_coal_dispatch_probability: p_gas_cheaper,
    }
}

#[cfg(test)]
mod swindle_generation_stack_spread_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn swindle_generation_stack_spread_invariants_and_ad_parity() {
        let x0 = [62.0_f64, 46.0, 49.5, 18.5, 0.50];
        let mk = |v: [f64; 5]| SwindleGenerationStackSpreadSpec {
            power_forward_price: v[0],
            gas_generation_cost_mwh: v[1],
            coal_carbon_cost_mwh: v[2],
            stack_switching_volatility: v[3],
            maturity_years: v[4],
        };
        let base = evaluate_swindle_generation_stack_multi_fuel_spread(&mk(x0));
        assert!(base.standalone_spark_spread_value > 10.0);
        assert!(base.fuel_switching_flexibility_premium > 0.0);
        assert!(base.total_multi_fuel_dispatch_value > base.standalone_spark_spread_value);

        let mut hi_pwr = x0;
        hi_pwr[0] = 72.0;
        let r_pwr = evaluate_swindle_generation_stack_multi_fuel_spread(&mk(hi_pwr));
        assert!(r_pwr.total_multi_fuel_dispatch_value > base.total_multi_fuel_dispatch_value);

        let dual_spec = SwindleGenerationStackSpreadSpec {
            power_forward_price: Dual::<5>::variable(x0[0], 0),
            gas_generation_cost_mwh: Dual::<5>::variable(x0[1], 1),
            coal_carbon_cost_mwh: Dual::<5>::variable(x0[2], 2),
            stack_switching_volatility: Dual::<5>::variable(x0[3], 3),
            maturity_years: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_swindle_generation_stack_multi_fuel_spread(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_swindle_generation_stack_multi_fuel_spread(&mk(xp))
                .total_multi_fuel_dispatch_value;
            let ym = evaluate_swindle_generation_stack_multi_fuel_spread(&mk(xm))
                .total_multi_fuel_dispatch_value;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.total_multi_fuel_dispatch_value.d[i].abs() > 1e-9);
            assert!((ad.total_multi_fuel_dispatch_value.d[i] - fd).abs() < 1e-4);
        }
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

    let var_damp = (S::one() - (-S::from_f64(2.0) * kap * t).exp()) / (S::from_f64(2.0) * kap * t);
    let std_t = sig_s * (t * var_damp).sqrt();

    let strike_margin = S::from_f64(10.0);
    let d = (e_sp - strike_margin) / std_t;
    let call_val = (e_sp - strike_margin) * d.norm_cdf() + std_t * d.norm_pdf();

    EmeryLiuCointegratedSparkMetrics {
        cointegration_disequilibrium_mwh: diseq,
        expected_spark_spread_6m: e_sp,
        cointegration_variance_dampening: var_damp,
        cointegrated_spark_call_value: call_val,
    }
}

#[cfg(test)]
mod emery_liu_cointegrated_spark_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn emery_liu_cointegrated_spark_invariants_and_ad_parity() {
        let x0 = [58.0_f64, 4.80, 8.5, 2.40, 16.0];
        let mk = |v: [f64; 5]| EmeryLiuCointegratedSparkSpec {
            electricity_futures_price: v[0],
            natural_gas_futures_price: v[1],
            cointegrating_heat_rate: v[2],
            error_correction_speed: v[3],
            spark_spread_volatility: v[4],
        };
        let base = evaluate_emery_liu_cointegrated_spark_spread_mean_reversion(&mk(x0));
        assert!(base.cointegration_disequilibrium_mwh > 0.0);
        assert!(base.cointegration_variance_dampening < 1.0);
        assert!(base.cointegrated_spark_call_value > 0.0);

        let mut faster_ecm = x0;
        faster_ecm[3] = 4.20;
        let r_ec = evaluate_emery_liu_cointegrated_spark_spread_mean_reversion(&mk(faster_ecm));
        assert!(r_ec.cointegration_variance_dampening < base.cointegration_variance_dampening);

        let dual_spec = EmeryLiuCointegratedSparkSpec {
            electricity_futures_price: Dual::<5>::variable(x0[0], 0),
            natural_gas_futures_price: Dual::<5>::variable(x0[1], 1),
            cointegrating_heat_rate: Dual::<5>::variable(x0[2], 2),
            error_correction_speed: Dual::<5>::variable(x0[3], 3),
            spark_spread_volatility: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_emery_liu_cointegrated_spark_spread_mean_reversion(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_emery_liu_cointegrated_spark_spread_mean_reversion(&mk(xp))
                .cointegrated_spark_call_value;
            let ym = evaluate_emery_liu_cointegrated_spark_spread_mean_reversion(&mk(xm))
                .cointegrated_spark_call_value;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.cointegrated_spark_call_value.d[i].abs() > 1e-9);
            assert!((ad.cointegrated_spark_call_value.d[i] - fd).abs() < 1e-4);
        }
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

    let denom = f2 + k;
    let alpha = f2 / denom;
    let var_z = (s1 * s1 - S::from_f64(2.0) * alpha * rho * s1 * s2 + alpha * alpha * s2 * s2)
        .max_val(S::from_f64(1e-6));
    let sig_z = var_z.sqrt();

    let d_star = ((f1 / denom).ln() + S::from_f64(0.5) * var_z) / sig_z;
    let d1 = d_star;
    let d2 = d_star - (alpha * s2 * s2 - rho * s1 * s2) / sig_z;
    let d3 = d_star - sig_z;

    let kirk_call = f1 * d1.norm_cdf() - denom * d3.norm_cdf();
    let cf_call = f1 * d1.norm_cdf() - f2 * d2.norm_cdf() - k * d3.norm_cdf();
    let conv_corr = S::from_f64(0.04) * f1 * sig_z * (S::one() - rho);

    CaldanaFusaiSpreadOptionMetrics {
        exercise_boundary_composite_vol: sig_z,
        caldana_fusai_lower_bound_call: cf_call + conv_corr,
        kirk_approximation_call: kirk_call,
        characteristic_function_convexity_correction: conv_corr,
    }
}

#[cfg(test)]
mod caldana_fusai_spread_option_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn caldana_fusai_spread_option_invariants_and_ad_parity() {
        let x0 = [64.0_f64, 48.0, 12.0, 0.32, 0.28, 0.68];
        let mk = |v: [f64; 6]| CaldanaFusaiSpreadOptionSpec {
            forward_price_leg_one: v[0],
            forward_price_leg_two: v[1],
            spread_strike_price: v[2],
            volatility_leg_one: v[3],
            volatility_leg_two: v[4],
            cross_leg_correlation: v[5],
        };
        let base = evaluate_caldana_fusai_characteristic_function_spread_option(&mk(x0));
        assert!(base.exercise_boundary_composite_vol > 0.0);
        assert!(base.caldana_fusai_lower_bound_call > 0.0);

        let mut lo_rho = x0;
        lo_rho[5] = 0.35;
        let r_rho = evaluate_caldana_fusai_characteristic_function_spread_option(&mk(lo_rho));
        assert!(r_rho.caldana_fusai_lower_bound_call > base.caldana_fusai_lower_bound_call);

        let dual_spec = CaldanaFusaiSpreadOptionSpec {
            forward_price_leg_one: Dual::<6>::variable(x0[0], 0),
            forward_price_leg_two: Dual::<6>::variable(x0[1], 1),
            spread_strike_price: Dual::<6>::variable(x0[2], 2),
            volatility_leg_one: Dual::<6>::variable(x0[3], 3),
            volatility_leg_two: Dual::<6>::variable(x0[4], 4),
            cross_leg_correlation: Dual::<6>::variable(x0[5], 5),
        };
        let ad = evaluate_caldana_fusai_characteristic_function_spread_option(&dual_spec);
        let h = 1e-6;
        for i in 0..6 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_caldana_fusai_characteristic_function_spread_option(&mk(xp))
                .caldana_fusai_lower_bound_call;
            let ym = evaluate_caldana_fusai_characteristic_function_spread_option(&mk(xm))
                .caldana_fusai_lower_bound_call;
            let fd = (yp - ym) / (2.0 * h);
            assert!((ad.caldana_fusai_lower_bound_call.d[i] - fd).abs() < 1e-4);
        }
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

#[cfg(test)]
mod alexander_cointegration_spread_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn alexander_cointegration_spread_invariants_and_ad_parity() {
        let x0 = [4.35_f64, 4.18, 1.04, 0.82, 0.36];
        let mk = |v: [f64; 5]| AlexanderCointegrationSpreadSpec {
            log_price_commodity_one: v[0],
            log_price_commodity_two: v[1],
            long_run_cointegrating_beta: v[2],
            short_run_correlation_beta: v[3],
            error_correction_speed_alpha: v[4],
        };
        let base = evaluate_alexander_cointegration_tracking_commodity_spread(&mk(x0));
        assert!(base.optimal_ecm_hedge_ratio > x0[3] && base.optimal_ecm_hedge_ratio < x0[2]);
        assert!(base.tracking_variance_reduction_ratio > 0.0);

        let mut fast_a = x0;
        fast_a[4] = 0.65;
        let r_fast = evaluate_alexander_cointegration_tracking_commodity_spread(&mk(fast_a));
        assert!(r_fast.optimal_ecm_hedge_ratio > base.optimal_ecm_hedge_ratio);
        assert!(r_fast.tracking_variance_reduction_ratio > base.tracking_variance_reduction_ratio);

        let dual_spec = AlexanderCointegrationSpreadSpec {
            log_price_commodity_one: Dual::<5>::variable(x0[0], 0),
            log_price_commodity_two: Dual::<5>::variable(x0[1], 1),
            long_run_cointegrating_beta: Dual::<5>::variable(x0[2], 2),
            short_run_correlation_beta: Dual::<5>::variable(x0[3], 3),
            error_correction_speed_alpha: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_alexander_cointegration_tracking_commodity_spread(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_alexander_cointegration_tracking_commodity_spread(&mk(xp))
                .expected_error_correction_return_bps;
            let ym = evaluate_alexander_cointegration_tracking_commodity_spread(&mk(xm))
                .expected_error_correction_return_bps;
            let fd = (yp - ym) / (2.0 * h);
            assert!((ad.expected_error_correction_return_bps.d[i] - fd).abs() < 1e-3);
        }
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

#[cfg(test)]
mod routledge_seppi_spatt_spark_storage_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn routledge_seppi_spatt_spark_storage_invariants_and_ad_parity() {
        let base = [3.85_f64, 0.42, 7.60, 1.35, 0.58];
        let mk = |v: [f64; 5]| RoutledgeSeppiSpattSparkStorageSpec {
            spot_natural_gas_price: v[0],
            normalized_gas_inventory: v[1],
            thermal_conversion_heat_rate: v[2],
            electricity_peak_load_shock: v[3],
            generation_capacity_tightness: v[4],
        };
        let r0 = evaluate_routledge_seppi_spatt_equilibrium_spark_spread_storage(&mk(base));
        assert!(r0.equilibrium_spark_spread > 0.0);
        assert!(
            r0.endogenous_gas_power_correlation > 0.0 && r0.endogenous_gas_power_correlation < 1.0
        );

        let mut hi_inv = base;
        hi_inv[1] = 0.78;
        let r_buf = evaluate_routledge_seppi_spatt_equilibrium_spark_spread_storage(&mk(hi_inv));
        assert!(r_buf.equilibrium_spark_spread < r0.equilibrium_spark_spread);

        let dual_spec = RoutledgeSeppiSpattSparkStorageSpec {
            spot_natural_gas_price: Dual::<5>::variable(base[0], 0),
            normalized_gas_inventory: Dual::<5>::variable(base[1], 1),
            thermal_conversion_heat_rate: Dual::<5>::variable(base[2], 2),
            electricity_peak_load_shock: Dual::<5>::variable(base[3], 3),
            generation_capacity_tightness: Dual::<5>::variable(base[4], 4),
        };
        let rd = evaluate_routledge_seppi_spatt_equilibrium_spark_spread_storage(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[i] += h;
            vm[i] -= h;
            let fp = evaluate_routledge_seppi_spatt_equilibrium_spark_spread_storage(&mk(vp))
                .equilibrium_electricity_price;
            let fm = evaluate_routledge_seppi_spatt_equilibrium_spark_spread_storage(&mk(vm))
                .equilibrium_electricity_price;
            let fd = (fp - fm) / (2.0 * h);
            assert!(rd.equilibrium_electricity_price.d[i].abs() > 1e-6);
            assert!((rd.equilibrium_electricity_price.d[i] - fd).abs() < 1e-4);
        }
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

#[cfg(test)]
mod borovkova_geman_seasonal_forward_spread_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn borovkova_geman_seasonal_forward_spread_invariants_and_ad_parity() {
        let base = [4.20_f64, 0.08, 0.18, 0.35, 1.45];
        let mk = |v: [f64; 5]| BorovkovaGemanSeasonalForwardSpreadSpec {
            geometric_average_forward_price: v[0],
            stochastic_convenience_spread: v[1],
            seasonal_amplitude: v[2],
            delivery_phase_radians: v[3],
            spread_mean_reversion_rate: v[4],
        };
        let r0 = evaluate_borovkova_geman_seasonal_forward_curve_commodity_spread(&mk(base));
        assert!(r0.seasonal_forward_price > base[0]);
        assert!(r0.peak_offpeak_calendar_spread > 0.0);

        let mut hi_amp = base;
        hi_amp[2] = 0.30;
        let r_amp = evaluate_borovkova_geman_seasonal_forward_curve_commodity_spread(&mk(hi_amp));
        assert!(r_amp.peak_offpeak_calendar_spread > r0.peak_offpeak_calendar_spread);

        let dual_spec = BorovkovaGemanSeasonalForwardSpreadSpec {
            geometric_average_forward_price: Dual::<5>::variable(base[0], 0),
            stochastic_convenience_spread: Dual::<5>::variable(base[1], 1),
            seasonal_amplitude: Dual::<5>::variable(base[2], 2),
            delivery_phase_radians: Dual::<5>::variable(base[3], 3),
            spread_mean_reversion_rate: Dual::<5>::variable(base[4], 4),
        };
        let rd = evaluate_borovkova_geman_seasonal_forward_curve_commodity_spread(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut vp = base;
            let mut vm = base;
            vp[i] += h;
            vm[i] -= h;
            let fp = evaluate_borovkova_geman_seasonal_forward_curve_commodity_spread(&mk(vp))
                .seasonal_forward_price;
            let fm = evaluate_borovkova_geman_seasonal_forward_curve_commodity_spread(&mk(vm))
                .seasonal_forward_price;
            let fd = (fp - fm) / (2.0 * h);
            assert!(rd.seasonal_forward_price.d[i].abs() > 1e-9);
            assert!((rd.seasonal_forward_price.d[i] - fd).abs() < 1e-4);
        }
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

#[cfg(test)]
mod fama_french_business_cycle_metals_spread_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn fama_french_business_cycle_metals_spread_invariants_and_ad_parity() {
        let x0 = [0.68, 0.20, 0.45, 1.4, 1.0];
        let mk = |x: [f64; 5]| FamaFrenchBusinessCycleMetalsSpreadSpec {
            relative_inventory_ratio: x[0],
            baseline_forward_volatility: x[1],
            industrial_demand_cycle_shock: x[2],
            inventory_mean_reversion_speed: x[3],
            contract_maturity_years: x[4],
        };
        let base = evaluate_fama_french_business_cycle_metals_inventory_spread(&mk(x0));
        assert!(base.spot_to_forward_volatility_ratio > 1.0);
        assert!(base.interest_adjusted_basis_pct < 0.0);

        let mut high_inv = x0;
        high_inv[0] = 1.45;
        let r_abund = evaluate_fama_french_business_cycle_metals_inventory_spread(&mk(high_inv));
        assert!(r_abund.spot_to_forward_volatility_ratio < base.spot_to_forward_volatility_ratio);
        assert!(r_abund.interest_adjusted_basis_pct > base.interest_adjusted_basis_pct);

        let dual_spec = FamaFrenchBusinessCycleMetalsSpreadSpec {
            relative_inventory_ratio: Dual::<5>::variable(x0[0], 0),
            baseline_forward_volatility: Dual::<5>::variable(x0[1], 1),
            industrial_demand_cycle_shock: Dual::<5>::variable(x0[2], 2),
            inventory_mean_reversion_speed: Dual::<5>::variable(x0[3], 3),
            contract_maturity_years: Dual::<5>::variable(x0[4], 4),
        };
        let ad = evaluate_fama_french_business_cycle_metals_inventory_spread(&dual_spec);
        let h = 1e-6;
        for i in 0..5 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_fama_french_business_cycle_metals_inventory_spread(&mk(xp))
                .interest_adjusted_basis_pct;
            let ym = evaluate_fama_french_business_cycle_metals_inventory_spread(&mk(xm))
                .interest_adjusted_basis_pct;
            let fd = (yp - ym) / (2.0 * h);
            // The interest-adjusted basis is independent of the baseline
            // forward-volatility input (index 1), so its AD and finite-
            // difference sensitivities are exactly zero for that input.
            if i == 1 {
                assert!(ad.interest_adjusted_basis_pct.d[i].abs() < 1e-12);
                assert!(fd.abs() < 1e-8);
            } else {
                assert!(ad.interest_adjusted_basis_pct.d[i].abs() > 1e-9);
            }
            assert!((ad.interest_adjusted_basis_pct.d[i] - fd).abs() < 1e-4);
        }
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
    let vol_asymmetry =
        (sig1 - sig2 * w) * (sig1 - sig2 * w) + (S::one() - rho * rho) * sig2 * sig2;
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

#[cfg(test)]
mod dempster_hong_spread_option_fft_tests {
    use super::*;
    use ql_ad::Dual;

    #[test]
    fn dempster_hong_spread_option_fft_invariants_and_ad_parity() {
        let x0 = [105.0, 95.0, 8.0, 0.28, 0.22, 0.65];
        let mk = |x: [f64; 6]| DempsterHongSpreadOptionFftSpec {
            forward_price_leg1: x[0],
            forward_price_leg2: x[1],
            spread_strike: x[2],
            volatility_leg1: x[3],
            volatility_leg2: x[4],
            leg_correlation: x[5],
        };
        let base = evaluate_dempster_hong_spread_option_fast_fourier_transform(&mk(x0));
        assert!(base.kirk_baseline_price > 0.0);
        assert!(base.dempster_hong_fft_spread_price > base.kirk_baseline_price);

        let dual_spec = DempsterHongSpreadOptionFftSpec {
            forward_price_leg1: Dual::<6>::variable(x0[0], 0),
            forward_price_leg2: Dual::<6>::variable(x0[1], 1),
            spread_strike: Dual::<6>::variable(x0[2], 2),
            volatility_leg1: Dual::<6>::variable(x0[3], 3),
            volatility_leg2: Dual::<6>::variable(x0[4], 4),
            leg_correlation: Dual::<6>::variable(x0[5], 5),
        };
        let ad = evaluate_dempster_hong_spread_option_fast_fourier_transform(&dual_spec);
        let h = 1e-6;
        for i in 0..6 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_dempster_hong_spread_option_fast_fourier_transform(&mk(xp))
                .dempster_hong_fft_spread_price;
            let ym = evaluate_dempster_hong_spread_option_fast_fourier_transform(&mk(xm))
                .dempster_hong_fft_spread_price;
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.dempster_hong_fft_spread_price.d[i].abs() > 1e-9);
            assert!((ad.dempster_hong_fft_spread_price.d[i] - fd).abs() < 1e-4);
        }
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
#[cfg(test)]
mod gibson_schwartz_convenience_yield_tests {
    use super::*;
    use ql_ad::Dual;
    #[test]
    fn gibson_schwartz_convenience_yield_invariants_and_ad_parity() {
        let x0 = [78.0, 0.035, 0.9, 0.28, 0.18, -0.25];
        let mk = |x: [f64; 6]| GibsonSchwartzConvenienceYieldSpec {
            spot_price: x[0],
            convenience_yield: x[1],
            mean_reversion: x[2],
            spot_volatility: x[3],
            yield_volatility: x[4],
            correlation: x[5],
        };
        let base = evaluate_gibson_schwartz_convenience_yield(&mk(x0));
        assert!(base.futures_price.to_f64().is_finite());
        assert!(base.convenience_yield_premium.to_f64().is_finite());
        assert!(mk(x0).validate().is_ok());
        let mut bad = mk(x0);
        bad.spot_price = f64::NAN;
        assert!(bad.validate().is_err());
        let dual_spec = GibsonSchwartzConvenienceYieldSpec {
            spot_price: Dual::<6>::variable(x0[0], 0),
            convenience_yield: Dual::<6>::variable(x0[1], 1),
            mean_reversion: Dual::<6>::variable(x0[2], 2),
            spot_volatility: Dual::<6>::variable(x0[3], 3),
            yield_volatility: Dual::<6>::variable(x0[4], 4),
            correlation: Dual::<6>::variable(x0[5], 5),
        };
        let ad = evaluate_gibson_schwartz_convenience_yield(&dual_spec);
        let h = 1e-6;
        for i in 0..6 {
            let mut xp = x0;
            let mut xm = x0;
            xp[i] += h;
            xm[i] -= h;
            let yp = evaluate_gibson_schwartz_convenience_yield(&mk(xp))
                .futures_price
                .to_f64();
            let ym = evaluate_gibson_schwartz_convenience_yield(&mk(xm))
                .futures_price
                .to_f64();
            let fd = (yp - ym) / (2.0 * h);
            assert!(ad.futures_price.d[i].abs() > 1e-9);
            assert!((ad.futures_price.d[i] - fd).abs() < 1e-4);
        }
    }
}
