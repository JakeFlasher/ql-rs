use ql_ad::{Real, TapeScope};
use ql_mc::PhiloxRng;
use thiserror::Error;

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum FxTarfError {
    #[error("invalid FX TARF input: {0}")]
    InvalidInput(&'static str),
    #[error("non-finite FX TARF output")]
    NonFiniteOutput,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum FxTarfCapConvention {
    ExactCap,
    FullCouponAtKnockOut,
}
#[derive(Clone, Debug)]
pub struct FxTarfSpec<T: Real> {
    pub notional: T,
    pub spot: T,
    pub strike: T,
    pub r_dom: T,
    pub r_for: T,
    pub vol: T,
    pub fixing_times: Vec<f64>,
    pub target_profit: T,
    pub downside_leverage: T,
    pub is_exporter_call: bool,
    pub cap_convention: FxTarfCapConvention,
    pub smoothing_eps: f64,
}
#[derive(Copy, Clone, Debug)]
pub struct FxTarfValuation<T: Real> {
    pub npv: T,
    pub expected_knockout_time: T,
    pub expected_accumulated_profit: T,
}

/// Checked AD-compatible Monte Carlo FX TARF pricer with tape rollback on error.
pub fn try_price_fx_tarf_mc_ad<T: Real>(
    spec: &FxTarfSpec<T>,
    n_paths: usize,
    seed: u64,
) -> Result<FxTarfValuation<T>, FxTarfError> {
    TapeScope::rollback_on_err(|| {
        if n_paths == 0 {
            return Err(FxTarfError::InvalidInput("n_paths must be positive"));
        }
        if [
            spec.notional,
            spec.spot,
            spec.strike,
            spec.r_dom,
            spec.r_for,
            spec.vol,
            spec.target_profit,
            spec.downside_leverage,
        ]
        .iter()
        .any(|x| !x.all_lanes_finite())
        {
            return Err(FxTarfError::InvalidInput(
                "TARF parameters must have finite AD lanes",
            ));
        }
        if !spec.smoothing_eps.is_finite() || spec.smoothing_eps < 0.0 {
            return Err(FxTarfError::InvalidInput(
                "smoothing_eps must be finite and non-negative",
            ));
        }
        if spec.notional.val() < 0.0
            || spec.spot.val() <= 0.0
            || spec.strike.val() <= 0.0
            || spec.target_profit.val() <= 0.0
            || spec.vol.val() < 0.0
            || spec.downside_leverage.val() < 0.0
        {
            return Err(FxTarfError::InvalidInput(
                "TARF requires positive spot/strike/target_profit and non-negative notional/vol/leverage",
            ));
        }
        if spec.fixing_times.is_empty()
            || spec
                .fixing_times
                .iter()
                .any(|&t| !t.is_finite() || t <= 0.0)
            || spec.fixing_times.windows(2).any(|w| w[1] <= w[0])
        {
            return Err(FxTarfError::InvalidInput(
                "fixing_times must be non-empty, finite, positive, and strictly increasing",
            ));
        }
        let val = price_fx_tarf_mc_ad(spec, n_paths, seed);
        if ![
            val.npv,
            val.expected_knockout_time,
            val.expected_accumulated_profit,
        ]
        .iter()
        .all(|x| x.all_lanes_finite())
        {
            return Err(FxTarfError::NonFiniteOutput);
        }
        Ok(val)
    })
}

pub fn price_fx_tarf_mc_ad<T: Real>(
    spec: &FxTarfSpec<T>,
    n_paths: usize,
    seed: u64,
) -> FxTarfValuation<T> {
    if spec.fixing_times.is_empty() || n_paths == 0 {
        return FxTarfValuation {
            npv: T::zero(),
            expected_knockout_time: T::zero(),
            expected_accumulated_profit: T::zero(),
        };
    }
    let rng = PhiloxRng::new(seed);
    let eps = T::from_f64(spec.smoothing_eps.max(1e-6));
    // Cancellation-free C^\infty softplus w * ln(1 + exp(u / w)) and its exact
    // derivative sigmoid 1 / (1 + exp(-u / w)), with exponential tail decay and
    // 6x smaller third-derivative curvature than algebraic sqrt smoothing.
    let softplus = |u: T| {
        let t = u / eps;
        if t.val() > 40.0 {
            u
        } else if t.val() < -40.0 {
            T::zero()
        } else if t.val() >= 0.0 {
            u + eps * (-t).exp().ln_1p()
        } else {
            eps * t.exp().ln_1p()
        }
    };
    let sigmoid = |u: T| {
        let t = u / eps;
        if t.val() > 40.0 {
            T::one()
        } else if t.val() < -40.0 {
            T::zero()
        } else if t.val() >= 0.0 {
            T::one() / (T::one() + (-t).exp())
        } else {
            let e = t.exp();
            e / (T::one() + e)
        }
    };
    let base_drift = spec.r_dom - spec.r_for - spec.vol * spec.vol * 0.5;
    let eta = T::from_f64(if spec.is_exporter_call { 1.0 } else { -1.0 });
    let mut dt_vec = vec![0.0; spec.fixing_times.len()];
    let mut sqrt_dt_vec = vec![0.0; spec.fixing_times.len()];
    let mut drift_dt_vec = vec![T::zero(); spec.fixing_times.len()];
    let mut df_vec = vec![T::zero(); spec.fixing_times.len()];
    let mut prev_t = 0.0;
    for (m, &time) in spec.fixing_times.iter().enumerate() {
        let dt = (time - prev_t).max(0.0);
        dt_vec[m] = dt;
        sqrt_dt_vec[m] = dt.sqrt();
        drift_dt_vec[m] = base_drift * T::from_f64(dt);
        df_vec[m] = (-spec.r_dom * T::from_f64(time)).exp();
        prev_t = time;
    }
    let mut pv = T::zero();
    let mut kt = T::zero();
    let mut ap = T::zero();
    for p in 0..n_paths {
        let sign = if p % 2 == 0 { 1.0 } else { -1.0 };
        let pair = (p / 2) as u64;
        let mut spot = spec.spot;
        let mut acc_raw = T::zero();
        let mut acc_capped = T::zero();
        let mut path_pv = T::zero();
        let mut knocked = T::zero();
        for (m, _) in spec.fixing_times.iter().enumerate() {
            let z = rng.normal4(pair, m as u32)[0] * sign;
            spot *= (drift_dt_vec[m] + spec.vol * T::from_f64(sqrt_dt_vec[m] * z)).exp();
            let x = eta * (spot - spec.strike);
            let gain = softplus(x);
            let loss = softplus(-x);
            let room = spec.target_profit - acc_raw;
            let alive = sigmoid(room);
            let capped = match spec.cap_convention {
                FxTarfCapConvention::ExactCap => softplus(room) - softplus(room - gain),
                FxTarfCapConvention::FullCouponAtKnockOut => alive * gain,
            };
            let cf = spec.notional * df_vec[m] * (capped - alive * spec.downside_leverage * loss);
            path_pv += cf;
            acc_raw += gain;
            acc_capped += capped;
            knocked += alive * T::from_f64(dt_vec[m]);
        }
        pv += path_pv;
        kt += knocked;
        ap += acc_capped;
    }
    let inv = T::from_f64(1.0 / n_paths as f64);
    FxTarfValuation {
        npv: pv * inv,
        expected_knockout_time: kt * inv,
        expected_accumulated_profit: ap * inv,
    }
}

#[derive(Clone, Debug)]
pub struct WystupFxStructuredProductSpec<T: Real = f64> {
    pub spot: T,
    pub accumulator_strike: T,
    pub knockout_barrier: T,
    pub downside_gearing: T,
    pub domestic_rate: T,
    pub foreign_rate: T,
    pub volatility: T,
    pub fixing_times: Vec<T>,
    pub guaranteed_fixings: usize,
    pub dcd_conversion_strike: T,
    pub dcd_tenor: T,
}
#[derive(Copy, Clone, Debug)]
pub struct WystupFxStructuredProductReport<T: Real = f64> {
    pub bgk_shifted_barrier: T,
    pub guaranteed_period_npv: T,
    pub ko_protected_strip_npv: T,
    pub total_accumulator_npv: T,
    pub unbarriered_strip_npv: T,
    pub fair_zero_cost_accumulator_strike: T,
    pub dcd_embedded_put_premium_pct: T,
    pub dcd_enhanced_yield_rate: T,
    pub dcd_yield_pickup_bps: T,
}
struct AccumulatorStrip<'a, T: Real> {
    spec: &'a WystupFxStructuredProductSpec<T>,
    barrier: T,
    is_up: bool,
    smiles: Vec<crate::FxVannaVolgaSmile<T>>,
}
impl<'a, T: Real> AccumulatorStrip<'a, T> {
    fn new(s: &'a WystupFxStructuredProductSpec<T>) -> Self {
        let m = s.fixing_times.len();
        let dt = s.fixing_times.last().copied().unwrap_or(T::one()) / m as f64;
        let beta = T::from_f64(0.5825971579390107);
        let is_up = s.knockout_barrier.val() >= s.spot.val();
        let dir = if is_up { T::one() } else { -T::one() };
        let be = s.knockout_barrier * (dir * beta * s.volatility * dt.sqrt()).exp();
        let smiles: Vec<crate::FxVannaVolgaSmile<T>> = s
            .fixing_times
            .iter()
            .skip(s.guaranteed_fixings)
            .map(|&t| {
                crate::FxVannaVolgaSmile::new(
                    s.spot,
                    s.domestic_rate,
                    s.foreign_rate,
                    t,
                    crate::FxSmileQuote {
                        atm_vol: s.volatility,
                        rr_25d: T::zero(),
                        bf_25d: T::zero(),
                    },
                )
            })
            .collect();
        Self {
            spec: s,
            barrier: be,
            is_up,
            smiles,
        }
    }
    fn unbarriered_fixing(&self, strike: T, t: T) -> T {
        let s = self.spec;
        let price = |is_call| {
            crate::garman_kohlhagen_price(
                s.spot,
                strike,
                s.volatility,
                t,
                s.domestic_rate,
                s.foreign_rate,
                is_call,
            )
        };
        price(true) - s.downside_gearing * price(false)
    }

    fn guaranteed_and_total(&self, strike: T) -> (T, T) {
        let s = self.spec;
        let mut guaranteed = T::zero();
        for &t in s.fixing_times.iter().take(s.guaranteed_fixings) {
            guaranteed += self.unbarriered_fixing(strike, t);
        }
        let mut total = guaranteed;
        for smile in &self.smiles {
            let price =
                |is_call| smile.price_knock_out_barrier(strike, self.barrier, self.is_up, is_call);
            total += price(true) - s.downside_gearing * price(false);
        }
        (guaranteed, total)
    }

    fn value(&self, strike: T) -> T {
        self.guaranteed_and_total(strike).1
    }
}
impl<T: Real> WystupFxStructuredProductSpec<T> {
    fn primal<U: Real>(&self) -> WystupFxStructuredProductSpec<U> {
        WystupFxStructuredProductSpec {
            spot: U::from_f64(self.spot.val()),
            accumulator_strike: U::from_f64(self.accumulator_strike.val()),
            knockout_barrier: U::from_f64(self.knockout_barrier.val()),
            downside_gearing: U::from_f64(self.downside_gearing.val()),
            domestic_rate: U::from_f64(self.domestic_rate.val()),
            foreign_rate: U::from_f64(self.foreign_rate.val()),
            volatility: U::from_f64(self.volatility.val()),
            dcd_conversion_strike: U::from_f64(self.dcd_conversion_strike.val()),
            dcd_tenor: U::from_f64(self.dcd_tenor.val()),
            fixing_times: self
                .fixing_times
                .iter()
                .map(|t| U::from_f64(t.val()))
                .collect(),
            guaranteed_fixings: self.guaranteed_fixings,
        }
    }
}

fn accumulator_fair_strike<T: Real>(
    s: &WystupFxStructuredProductSpec<T>,
    prepared: &AccumulatorStrip<'_, T>,
) -> Result<T, crate::FxError> {
    let scalar_spec = s.primal::<f64>();
    let scalar = AccumulatorStrip::new(&scalar_spec);
    let (mut lo, mut hi) = (s.spot.val() * 0.25, s.spot.val() * 1.75);
    for _ in 0..64 {
        let (a, b) = (scalar.value(lo), scalar.value(hi));
        if !a.is_finite() || !b.is_finite() {
            return Err(crate::FxError::InvalidQuote);
        }
        if a == 0.0 || b == 0.0 || a.signum() != b.signum() {
            break;
        }
        lo *= 0.5;
        hi *= 2.0;
    }
    let root = ql_math::brent_solve(|k| scalar.value(k), lo, hi, 1e-13, 128)
        .map_err(|_| crate::FxError::InvalidQuote)?;
    if scalar.value(root).abs() > 1e-10 * s.spot.val().max(1.0) {
        return Err(crate::FxError::InvalidQuote);
    }
    let jet_spec = s.primal::<ql_ad::Dual<1>>();
    let slope = AccumulatorStrip::new(&jet_spec)
        .value(ql_ad::Dual::variable(root, 0))
        .d[0];
    if !slope.is_finite() || slope.abs() < 1e-14 {
        return Err(crate::FxError::InvalidQuote);
    }
    let mut lifted = T::from_f64(root);
    // Two centred Newton corrections recover the complete implicit Hessian:
    // the second live residual supplies both mixed slope terms and f_xx.
    for _ in 0..2 {
        let residual = prepared.value(lifted);
        lifted -= (residual - residual.val()) / slope;
    }
    if !lifted.all_lanes_finite() {
        return Err(crate::FxError::InvalidQuote);
    }
    Ok(lifted)
}

pub fn evaluate_wystup_fx_accumulator_and_dcd<T: Real>(
    s: &WystupFxStructuredProductSpec<T>,
) -> WystupFxStructuredProductReport<T> {
    let m = s.fixing_times.len();
    if m == 0 {
        return WystupFxStructuredProductReport {
            bgk_shifted_barrier: s.knockout_barrier,
            guaranteed_period_npv: T::zero(),
            ko_protected_strip_npv: T::zero(),
            total_accumulator_npv: T::zero(),
            unbarriered_strip_npv: T::zero(),
            fair_zero_cost_accumulator_strike: s.accumulator_strike,
            dcd_embedded_put_premium_pct: T::zero(),
            dcd_enhanced_yield_rate: s.domestic_rate,
            dcd_yield_pickup_bps: T::zero(),
        };
    }
    let prepared = AccumulatorStrip::new(s);
    let kf = accumulator_fair_strike(s, &prepared).unwrap_or_else(|_| T::from_f64(f64::NAN));
    let (guar, total) = prepared.guaranteed_and_total(s.accumulator_strike);
    let mut unbar = guar;
    for &t in s.fixing_times.iter().skip(s.guaranteed_fixings) {
        unbar += prepared.unbarriered_fixing(s.accumulator_strike, t);
    }
    let ko = total - guar;
    let put = crate::garman_kohlhagen_price(
        s.spot,
        s.dcd_conversion_strike,
        s.volatility,
        s.dcd_tenor,
        s.domestic_rate,
        s.foreign_rate,
        false,
    );
    let prem = put / s.dcd_conversion_strike;
    let pickup =
        (s.domestic_rate * s.dcd_tenor).exp() / s.dcd_tenor.max_val(T::from_f64(1e-12)) * prem;
    WystupFxStructuredProductReport {
        bgk_shifted_barrier: prepared.barrier,
        guaranteed_period_npv: guar,
        ko_protected_strip_npv: ko,
        total_accumulator_npv: total,
        unbarriered_strip_npv: unbar,
        fair_zero_cost_accumulator_strike: kf,
        dcd_embedded_put_premium_pct: prem,
        dcd_enhanced_yield_rate: s.domestic_rate + pickup,
        dcd_yield_pickup_bps: T::from_f64(10000.0) * pickup,
    }
}

fn tarf_gh12() -> ([f64; 12], [f64; 12]) {
    let z = [
        -5.500901704467748,
        -4.2718258479322815,
        -3.2237098287700974,
        -2.2594644510007993,
        -1.3403751971516167,
        -0.44440300194413895,
        0.44440300194413895,
        1.3403751971516167,
        2.2594644510007993,
        3.2237098287700974,
        4.2718258479322815,
        5.500901704467748,
    ];
    let w = [
        1.499927167637168e-07,
        4.837184922590628e-05,
        0.002203380687533199,
        0.02911668791236415,
        0.14696704804532998,
        0.32166436151283,
        0.32166436151283,
        0.14696704804532998,
        0.02911668791236415,
        0.002203380687533199,
        4.837184922590628e-05,
        1.499927167637168e-07,
    ];
    (z, w)
}
fn tarf_pos<T: Real>(x: T) -> T {
    T::from_f64(0.5) * (x + (x * x + T::from_f64(1e-12)).sqrt())
}
pub fn evaluate_wystup_pivot_tarf_and_corridor_strip<T: Real>(
    s: &WystupPivotTarfCorridorSpec<T>,
) -> WystupPivotTarfCorridorReport<T> {
    let (z, w) = tarf_gh12();
    let mut first_gain = T::zero();
    let mut first_loss = T::zero();
    let mut surv = Vec::with_capacity(s.fixing_times.len());
    let mut corr = Vec::with_capacity(s.fixing_times.len());
    let mut target = T::zero();
    let mut active = T::zero();
    let mut strip = T::zero();
    let mut unbarriered = T::zero();
    let inv_cap = T::one() / s.target_redemption_cap.max_val(T::from_f64(1e-8));
    for (j, &ti_raw) in s.fixing_times.iter().enumerate() {
        let ti = ti_raw.max_val(T::from_f64(1e-8));
        let f = s.spot * ((s.domestic_rate - s.foreign_rate) * ti).exp();
        let st = s.volatility.abs() * ti.sqrt();
        let half_st_sq = T::from_f64(0.5) * st * st;
        let mut gain = T::zero();
        let mut loss = T::zero();
        let mut pin = T::zero();
        for k in 0..12 {
            let wk = T::from_f64(w[k]);
            let x = f * (st * T::from_f64(z[k]) - half_st_sq).exp();
            let low = T::one() / (T::one() + ((s.strike_low - x) * T::from_f64(80.0)).exp());
            let high = T::one() / (T::one() + ((x - s.strike_high) * T::from_f64(80.0)).exp());
            let mid = low * high;
            gain += wk * tarf_pos(x - s.strike_pivot) * s.upside_gearing * mid;
            loss += wk * tarf_pos(s.strike_pivot - x) * s.downside_gearing * (T::one() - mid);
            pin += wk * mid;
        }
        if j == 0 {
            first_gain = gain;
            first_loss = loss;
        }
        let disc = (-s.domestic_rate * ti).exp();
        let p = (-target * inv_cap).exp();
        surv.push(p);
        corr.push(pin);
        active += p;
        let cash = (gain - loss) * disc;
        unbarriered += cash;
        strip += p * cash;
        target += gain * T::from_f64(0.25) * disc;
    }
    let client = strip.max_val(T::zero());
    let give = tarf_pos(unbarriered - client);
    WystupPivotTarfCorridorReport {
        single_fixing_expected_pivot_gain: first_gain,
        single_fixing_expected_tail_loss: first_loss,
        fixing_survival_probabilities: surv,
        expected_active_fixings: active,
        pivot_tarf_client_npv: client,
        unbarriered_pivot_strip_npv: unbarriered.max_val(client),
        target_knockout_giveup_value: give,
        corridor_in_range_probabilities: corr,
    }
}

#[derive(Clone, Debug)]
pub struct WystupPivotTarfCorridorSpec<T: Real = f64> {
    pub spot: T,
    pub strike_low: T,
    pub strike_pivot: T,
    pub strike_high: T,
    pub downside_gearing: T,
    pub upside_gearing: T,
    pub target_redemption_cap: T,
    pub domestic_rate: T,
    pub foreign_rate: T,
    pub volatility: T,
    pub fixing_times: Vec<T>,
}
#[derive(Clone, Debug)]
pub struct WystupPivotTarfCorridorReport<T: Real = f64> {
    pub single_fixing_expected_pivot_gain: T,
    pub single_fixing_expected_tail_loss: T,
    pub fixing_survival_probabilities: Vec<T>,
    pub expected_active_fixings: T,
    pub pivot_tarf_client_npv: T,
    pub unbarriered_pivot_strip_npv: T,
    pub target_knockout_giveup_value: T,
    pub corridor_in_range_probabilities: Vec<T>,
}

#[derive(Clone, Debug)]
pub struct FxAccumulatorSpec<T: Real = f64> {
    pub base_notional_per_fixing: T,
    pub spot: T,
    pub strike: T,
    pub knockout_barrier: T,
    pub r_dom: T,
    pub r_for: T,
    pub vol: T,
    pub fixing_times: Vec<f64>,
    pub guaranteed_fixings: usize,
    pub downside_gearing: T,
    pub is_accumulator: bool,
    pub smoothing_eps: f64,
}

#[derive(Copy, Clone, Debug)]
pub struct FxAccumulatorValuation<T: Real> {
    pub npv: T,
    pub expected_active_fixings: T,
    pub no_knockout_strip_npv: T,
}

pub fn price_fx_accumulator_strip_no_ko<T: Real>(spec: &FxAccumulatorSpec<T>) -> T {
    let mut sum = T::zero();
    for &t in &spec.fixing_times {
        if t <= 0.0 {
            continue;
        }
        let t_t = T::from_f64(t);
        let c = crate::garman_kohlhagen_price(
            spec.spot,
            spec.strike,
            spec.vol,
            t_t,
            spec.r_dom,
            spec.r_for,
            true,
        );
        let p = crate::garman_kohlhagen_price(
            spec.spot,
            spec.strike,
            spec.vol,
            t_t,
            spec.r_dom,
            spec.r_for,
            false,
        );
        let unit = if spec.is_accumulator {
            c - spec.downside_gearing * p
        } else {
            p - spec.downside_gearing * c
        };
        sum += spec.base_notional_per_fixing * unit;
    }
    sum
}

pub fn price_fx_accumulator_mc_ad<T: Real>(
    spec: &FxAccumulatorSpec<T>,
    n_paths: usize,
    seed: u64,
) -> FxAccumulatorValuation<T> {
    let no_ko = price_fx_accumulator_strip_no_ko(spec);
    if spec.fixing_times.is_empty() || n_paths == 0 {
        return FxAccumulatorValuation {
            npv: T::zero(),
            expected_active_fixings: T::zero(),
            no_knockout_strip_npv: no_ko,
        };
    }
    let paths = n_paths.max(2);
    let rng = PhiloxRng::new(seed);
    let eps = T::from_f64(spec.smoothing_eps.max(1e-4));
    let eps_sq = eps * eps;
    let base_drift = spec.r_dom - spec.r_for - spec.vol * spec.vol * 0.5;
    let omega = if spec.is_accumulator { 1.0 } else { -1.0 };
    let mut sqrt_dt_vec = vec![0.0; spec.fixing_times.len()];
    let mut drift_dt_vec = vec![T::zero(); spec.fixing_times.len()];
    let mut df_vec = vec![T::zero(); spec.fixing_times.len()];
    let mut prev_t = 0.0;
    for (m, &t) in spec.fixing_times.iter().enumerate() {
        let dt = (t - prev_t).max(1e-8);
        sqrt_dt_vec[m] = dt.sqrt();
        drift_dt_vec[m] = base_drift * dt;
        df_vec[m] = (-spec.r_dom * t).exp();
        prev_t = t;
    }
    let mut sum_pv = T::zero();
    let mut sum_active = T::zero();

    for p in 0..paths {
        let sign = if p % 2 == 0 { 1.0 } else { -1.0 };
        let pair = (p / 2) as u64;
        let mut s = spec.spot;
        let mut alive = T::one();
        let mut path_pv = T::zero();
        let mut path_active = T::zero();

        for (m, _) in spec.fixing_times.iter().enumerate() {
            let z = rng.normal4(pair, m as u32)[0] * sign;
            s *= (drift_dt_vec[m] + spec.vol * (sqrt_dt_vec[m] * z)).exp();

            let bar_dist = (spec.knockout_barrier - s) * omega;
            let step_surv =
                T::from_f64(0.5) * (T::one() + bar_dist / (bar_dist * bar_dist + eps_sq).sqrt());
            alive *= step_surv;
            let w_active = if m < spec.guaranteed_fixings {
                T::one()
            } else {
                alive
            };

            let x = (s - spec.strike) * omega;
            let root = (x * x + T::from_f64(1e-12)).sqrt();
            let gain = (x + root) * 0.5;
            let loss = (-x + root) * 0.5;
            path_pv += spec.base_notional_per_fixing
                * df_vec[m]
                * w_active
                * (gain - spec.downside_gearing * loss);
            path_active += w_active;
        }
        sum_pv += path_pv;
        sum_active += path_active;
    }

    let inv = 1.0 / (paths as f64);
    FxAccumulatorValuation {
        npv: sum_pv * inv,
        expected_active_fixings: sum_active * inv,
        no_knockout_strip_npv: no_ko,
    }
}

/// Checked structured-product boundary, including fair-strike identifiability.
pub fn try_evaluate_wystup_fx_accumulator_and_dcd<T: Real>(
    s: &WystupFxStructuredProductSpec<T>,
) -> Result<WystupFxStructuredProductReport<T>, crate::FxError> {
    if [
        s.spot,
        s.accumulator_strike,
        s.knockout_barrier,
        s.downside_gearing,
        s.domestic_rate,
        s.foreign_rate,
        s.volatility,
        s.dcd_conversion_strike,
        s.dcd_tenor,
    ]
    .iter()
    .any(|x| !x.all_lanes_finite())
        || s.spot.val() <= 0.0
        || s.accumulator_strike.val() <= 0.0
        || s.knockout_barrier.val() <= 0.0
        || s.downside_gearing.val() < 0.0
        || s.volatility.val() <= 0.0
        || s.dcd_conversion_strike.val() <= 0.0
        || s.dcd_tenor.val() <= 0.0
        || s.fixing_times.is_empty()
        || s.fixing_times
            .iter()
            .any(|t| !t.all_lanes_finite() || t.val() <= 0.0)
        || s.fixing_times.windows(2).any(|w| w[1].val() <= w[0].val())
    {
        return Err(crate::FxError::InvalidQuote);
    }
    ql_ad::TapeScope::rollback_on_err(|| {
        let report = evaluate_wystup_fx_accumulator_and_dcd(s);
        if [
            report.bgk_shifted_barrier,
            report.guaranteed_period_npv,
            report.ko_protected_strip_npv,
            report.total_accumulator_npv,
            report.unbarriered_strip_npv,
            report.fair_zero_cost_accumulator_strike,
            report.dcd_embedded_put_premium_pct,
            report.dcd_enhanced_yield_rate,
            report.dcd_yield_pickup_bps,
        ]
        .iter()
        .any(|x| !x.all_lanes_finite())
        {
            return Err(crate::FxError::InvalidQuote);
        }
        Ok(report)
    })
}
