use crate::accumulator_and_tarf::FixingPrice;
use ql_ad::{CONST_IDX, Real, TapeScope, TapeVar, smooth_min_slice};
use ql_math::sample_moments::{AntitheticMean, MonteCarloMoments, OrderedSum};
use thiserror::Error;

/// Typed failures for the Monte Carlo autocallable service boundary.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum AutocallableError {
    #[error("invalid autocallable input: {0}")]
    InvalidInput(String),
}
#[derive(Clone, Debug, PartialEq)]
pub struct WorstOfAutocallableSpec<T: Real> {
    pub notional: T,
    /// Current quotes. Unless explicit reference fixings are supplied, each
    /// quote also sets the initial price for this valuation. Spot risk always
    /// holds the initial prices fixed.
    pub spots: Vec<T>,
    pub vols: Vec<T>,
    pub divs: Vec<T>,
    pub rate: T,
    pub correlation: Vec<Vec<T>>,
    pub observation_times: Vec<f64>,
    pub autocall_barriers: Vec<T>,
    pub redemption_bonuses: Vec<T>,
    pub coupon_barriers: Vec<T>,
    pub coupon_rates: Vec<T>,
    pub memory_coupon: bool,
    pub knock_in_barrier: T,
    pub put_strike: T,
    pub observe_ki_all_dates: bool,
    pub smoothing_half_width: f64,
    /// Normalized log-sum-exp temperature. Zero retains the first minimum at a tie.
    pub smooth_min_temp: f64,
}
#[derive(Clone, Debug, PartialEq)]
pub struct AutocallableRiskReport {
    pub price: f64,
    /// Population standard deviation of path prices divided by the square root of the path count.
    pub stderr: f64,
    pub autocall_probabilities: Vec<f64>,
    pub expected_life: f64,
    pub spot_deltas: Vec<f64>,
    pub vegas: Vec<f64>,
    pub rate_rho: f64,
    pub corr_cega: Vec<Vec<f64>>,
    /// Sample standard error across bin means, zero with a single bin.
    pub corr_cega_stderr: Vec<Vec<f64>>,
}

impl AutocallableRiskReport {
    fn in_cash(mut self, unit: f64) -> Self {
        if unit != 1. {
            self.price *= unit;
            self.stderr *= unit;
            self.rate_rho *= unit;
            for x in self.spot_deltas.iter_mut().chain(&mut self.vegas).chain(
                self.corr_cega
                    .iter_mut()
                    .chain(&mut self.corr_cega_stderr)
                    .flatten(),
            ) {
                *x *= unit;
            }
        }
        self
    }

    fn all_finite(&self) -> bool {
        self.price.is_finite()
            && self.stderr.is_finite()
            && self.expected_life.is_finite()
            && self.rate_rho.is_finite()
            && self.autocall_probabilities.iter().all(|x| x.is_finite())
            && self.spot_deltas.iter().all(|x| x.is_finite())
            && self.vegas.iter().all(|x| x.is_finite())
            && self
                .corr_cega
                .iter()
                .chain(&self.corr_cega_stderr)
                .flatten()
                .all(|x| x.is_finite())
    }
}

fn price_stderr(moments: &MonteCarloMoments, paths: usize) -> f64 {
    // A rejected path leaves the legacy report nonfinite for the checked APIs to detect.
    if moments.count() != paths {
        return f64::NAN;
    }
    if paths == 1 {
        return 0.0;
    }
    let n = paths as f64;
    moments
        .estimate()
        .map_or(f64::NAN, |(_, se)| se * ((n - 1.0) / n).sqrt())
}

fn bin_count(paths: usize, requested: usize, columns: usize) -> Result<usize, String> {
    let bins = requested.clamp(1, paths);
    // Both modes assign path p to p * bins / paths and keep a row of risk per bin.
    if (paths - 1).checked_mul(bins).is_none()
        || bins > isize::MAX as usize / size_of::<f64>() / columns.max(1)
    {
        return Err("autocallable risk bin dimensions overflow".into());
    }
    Ok(bins)
}

fn correlation_risk(
    n: usize,
    counts: &[usize],
    sensitivity: impl Fn(usize) -> f64,
    bin_sum: impl Fn(usize, usize) -> f64,
) -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
    let mut cega = vec![vec![0.0; n]; n];
    let mut errors = vec![vec![0.0; n]; n];
    let mut pair = 0;
    for i in 0..n {
        for j in 0..i {
            cega[i][j] = sensitivity(pair);
            cega[j][i] = cega[i][j];
            if counts.len() > 1 {
                let mut moments = MonteCarloMoments::default();
                let se = counts
                    .iter()
                    .enumerate()
                    .try_for_each(|(bin, &size)| moments.push(bin_sum(bin, pair) / size as f64))
                    .and_then(|_| moments.estimate())
                    .map_or(f64::NAN, |(_, se)| se);
                errors[i][j] = se;
                errors[j][i] = se;
            }
            pair += 1;
        }
    }
    (cega, errors)
}

/// Diagnostics returned alongside the single-sweep reverse-AAD autocallable risk report.
#[derive(Clone, Debug, PartialEq)]
pub struct AutocallableReverseAadDiagnostics {
    pub report: AutocallableRiskReport,
    /// Number of tape operations recorded in the shared prefix (inputs, Cholesky, drifts, discounts).
    pub prefix_tape_len: usize,
    /// Peak tape length observed across all Monte Carlo paths (`O(prefix + single_path)`).
    pub peak_tape_len: usize,
}
fn nrm(s: &mut u64) -> f64 {
    *s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
    let u = ((*s >> 11) as f64 + 0.5) / 9007199254740992.;
    *s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
    let v = ((*s >> 11) as f64 + 0.5) / 9007199254740992.;
    (-2. * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
}
fn chol<T: Real>(c: &[Vec<T>]) -> Result<Vec<T>, String> {
    let n = c.len();
    if n == 0 || c.iter().any(|r| r.len() != n) {
        return Err("invalid correlation".into());
    }
    let mut l = vec![T::zero(); n * n];
    chol_recurrence(n, |i, j| c[i][j], &mut l)?;
    Ok(l)
}
fn chol_recurrence<T: Real>(
    n: usize,
    entry: impl Fn(usize, usize) -> T,
    l: &mut [T],
) -> Result<(), String> {
    for i in 0..n {
        for j in 0..=i {
            let mut z = entry(i, j);
            for k in 0..j {
                z -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                if z.val() <= 0. {
                    return Err("non positive correlation".into());
                }
                l[i * n + j] = z.sqrt();
            } else {
                l[i * n + j] = z / l[j * n + j];
            }
        }
    }
    Ok(())
}

fn validate_reference(n: usize, reference: &[f64]) -> Result<(), AutocallableError> {
    if reference.len() != n || reference.iter().any(|x| !x.is_finite() || *x <= 0.) {
        return Err(AutocallableError::InvalidInput(
            "one positive finite reference fixing per asset required".into(),
        ));
    }
    Ok(())
}

// Simulate performance directly when the quoted spot has little exponent
// range left. The reference stays fixed under spot perturbations.
struct Fixing {
    reference: f64,
    rescale: bool,
}

impl Fixing {
    fn new(reference: f64) -> Self {
        let rescale = reference < f64::MIN_POSITIVE.sqrt() || reference > f64::MAX.sqrt();
        Self { reference, rescale }
    }
}

fn validate_dimensions<T: Real>(s: &WorstOfAutocallableSpec<T>) -> Result<usize, String> {
    let n = s.spots.len();
    if s.observation_times.is_empty() {
        return Err("empty observation_times".into());
    }
    if n == 0 || s.vols.len() != n || s.divs.len() != n {
        return Err("dimension mismatch".into());
    }
    if s.correlation.len() != n
        || s.correlation.iter().any(|row| row.len() != n)
        || s.autocall_barriers.is_empty()
        || s.redemption_bonuses.is_empty()
        || s.coupon_barriers.is_empty()
        || s.coupon_rates.is_empty()
    {
        return Err("dimension mismatch".into());
    }
    Ok(n)
}

// Each observation has one smoothed performance. Unpaid coupons and
// knock-ins are weighted only by paths that have survived the call.
struct AutocallPath<T: Real> {
    alive: T,
    unpaid: T,
    knocked_in: T,
    pv: OrderedSum<T>,
}

impl<T: Real> AutocallPath<T> {
    fn new() -> Self {
        Self {
            alive: T::one(),
            unpaid: T::zero(),
            knocked_in: T::zero(),
            pv: OrderedSum::default(),
        }
    }

    fn observe<U: Real>(
        &mut self,
        spec: &WorstOfAutocallableSpec<U>,
        lift: impl Fn(U) -> T,
        k: usize,
        worst: T,
        shift: f64,
        df: T,
    ) -> (T, bool) {
        // Legacy schedules repeat their last entry. Checked APIs require exact lengths.
        let at = |v: &[U]| lift(v[k.min(v.len() - 1)]);
        let b_call = at(&spec.autocall_barriers) - shift;
        let b_coupon = at(&spec.coupon_barriers) - shift;
        let width = spec.smoothing_half_width;
        let call = worst.smooth_heaviside_c2(b_call, width);
        let coupon = worst.smooth_heaviside_c2(b_coupon, width);
        let below = |barrier: T, event| {
            let distance = worst.val() - barrier.val();
            if distance > 0. && distance < width {
                barrier.smooth_heaviside_c2(worst, width)
            } else {
                T::one() - event
            }
        };
        let no_call = below(b_call, call);
        let available = self.unpaid + self.alive * at(&spec.coupon_rates);
        self.pv.add(df * coupon * available);
        if spec.memory_coupon {
            let no_reset = if b_coupon.val() <= b_call.val() {
                below(b_coupon, coupon)
            } else {
                no_call
            };
            self.unpaid = no_reset * available;
        }
        let called = self.alive * call;
        self.pv
            .add(self.alive * df * call * (T::one() + at(&spec.redemption_bonuses)));
        let remaining = self.alive * no_call;
        if spec.observe_ki_all_dates || k + 1 == spec.observation_times.len() {
            let barrier = lift(spec.knock_in_barrier) - shift;
            self.knocked_in = if barrier.val() >= b_call.val() {
                remaining
            } else {
                let hit = barrier.smooth_heaviside_c2(worst, spec.smoothing_half_width);
                self.knocked_in * no_call + (self.alive - self.knocked_in) * hit
            };
        }
        self.alive = remaining;
        (called, worst.val() - b_call.val() >= width.max(0.))
    }

    fn finish(mut self, worst: T, shift: f64, df: T, strike: T, notional: T) -> T {
        let gap = strike - shift - worst;
        let redemption = if (gap.val() - 1.).abs() < 1e-8 {
            // A surviving, knocked-in holder can lose almost all principal.
            (self.alive - self.knocked_in) + self.knocked_in * (worst - (strike - (1. + shift)))
        } else {
            self.alive - self.knocked_in * gap.max_val(T::zero())
        };
        self.pv.add(df * redemption);
        self.pv.value() * notional
    }
}

// Collect timing on the first forward sweep or the only reverse sweep.
struct CallTiming {
    probabilities: Vec<f64>,
    life: f64,
    time_unit: f64,
}

impl CallTiming {
    fn new(times: &[f64], paths: usize) -> Self {
        let last = times[times.len() - 1];
        Self {
            probabilities: vec![0.; times.len()],
            life: 0.,
            time_unit: if last > f64::MAX / paths as f64 {
                last
            } else {
                1.
            },
        }
    }

    fn finish(mut self, paths: usize) -> (Vec<f64>, f64) {
        let inv = 1. / paths as f64;
        for p in &mut self.probabilities {
            *p *= inv;
        }
        (self.probabilities, self.life * inv * self.time_unit)
    }
}

// Use units of notional when even a two-leg redemption could overflow the
// sum. Rescale reported cash and risk only after averaging, including bins.
fn cash_unit(notional: f64, paths: usize) -> f64 {
    if notional.abs() > (f64::MAX * 0.5) / paths as f64 {
        notional.abs()
    } else {
        1.
    }
}

struct Paths<'a, T: Real, U: Real, F> {
    spec: &'a WorstOfAutocallableSpec<U>,
    lift: F,
    amount: T,
    factor: Vec<T>,
    drift: Vec<T>,
    diffusion: Vec<T>,
    discounts: Vec<T>,
    fixings: Vec<Fixing>,
    normals: Vec<f64>,
    shocks: Vec<T>,
    levels: Vec<FixingPrice<T>>,
    performance: Vec<T>,
}

impl<'a, T: Real, U: Real, F: Fn(U) -> T + Copy> Paths<'a, T, U, F> {
    fn new(
        s: &'a WorstOfAutocallableSpec<U>,
        factor: Vec<T>,
        amount: T,
        lift: F,
        reference: impl Iterator<Item = f64>,
    ) -> Self {
        let n = s.spots.len();
        let m = s.observation_times.len();
        Self {
            spec: s,
            lift,
            amount,
            factor,
            drift: vec![T::zero(); n * m],
            diffusion: vec![T::zero(); n * m],
            discounts: vec![T::zero(); m],
            fixings: reference.map(Fixing::new).collect(),
            normals: vec![0.; n],
            shocks: vec![T::zero(); n],
            levels: vec![FixingPrice::from(T::zero()); n],
            performance: vec![T::zero(); n],
        }
    }

    fn prepare(&mut self, rate: T, vols: &[T]) {
        let mut prev = 0.;
        for (k, &time) in self.spec.observation_times.iter().enumerate() {
            let dt = time - prev;
            // Keep the legacy fallback only for invalid nonpositive intervals.
            let dt = if dt > 0. { dt } else { 1e-12 };
            let root = T::from_f64(dt.sqrt());
            for (i, &vol) in vols.iter().enumerate() {
                let j = k * vols.len() + i;
                let carry = rate - (self.lift)(self.spec.divs[i]);
                if !(f64::MIN_POSITIVE.sqrt()..=f64::MAX.sqrt()).contains(&vol.val().abs()) {
                    let step_vol = vol * root;
                    self.drift[j] = carry * dt - step_vol * step_vol * 0.5;
                    self.diffusion[j] = step_vol;
                } else {
                    self.drift[j] = (carry - vol * vol * 0.5) * dt;
                    self.diffusion[j] = vol * root;
                };
            }
            self.discounts[k] = (-rate * T::from_f64(time)).exp();
            prev = time;
        }
    }

    fn evaluate(&mut self, spots: &[T], mut rng: u64, mut timing: Option<&mut CallTiming>) -> T {
        let s = self.spec;
        let n = spots.len();
        let last = s.observation_times.len() - 1;
        for (i, &spot) in spots.iter().enumerate() {
            let fixing = &self.fixings[i];
            self.levels[i] = FixingPrice::from(if fixing.rescale {
                spot / fixing.reference
            } else {
                spot
            });
        }
        let mut path = AutocallPath::<T>::new();
        let (mut worst, mut shift) = (T::zero(), 0.);
        for (k, &time) in s.observation_times.iter().enumerate() {
            for z in &mut self.normals {
                *z = nrm(&mut rng);
            }
            for i in 0..n {
                let mut z = T::zero();
                for j in 0..=i {
                    z += self.factor[i * n + j] * T::from_f64(self.normals[j]);
                }
                self.shocks[i] = z;
            }
            for i in 0..n {
                let index = k * n + i;
                self.levels[i] = self.levels[i]
                    .advance(self.drift[index] + self.diffusion[index] * self.shocks[i]);
            }
            shift = FixingPrice::performances(&self.levels, &mut self.performance, |i| {
                let f = &self.fixings[i];
                if f.rescale { 1. } else { f.reference }
            });
            worst = smooth_min_slice(&self.performance, s.smooth_min_temp);
            let (called, stopped) = path.observe(s, self.lift, k, worst, shift, self.discounts[k]);
            if let Some(t) = timing.as_mut() {
                t.probabilities[k] += called.val();
                t.life += called.val() * (time / t.time_unit);
            }
            // Each path owns its random stream. Later market steps cannot
            // affect a called note, even if a future discount overflows.
            if stopped {
                return path.pv.value() * self.amount;
            }
        }
        if let Some(t) = timing {
            t.life += path.alive.val() * (s.observation_times[last] / t.time_unit);
        }
        path.finish(
            worst,
            shift,
            self.discounts[last],
            (self.lift)(s.put_strike),
            self.amount,
        )
    }
}

fn price_with_factor<T: Real>(
    s: &WorstOfAutocallableSpec<T>,
    factor: Vec<T>,
    reference: impl Iterator<Item = f64>,
    np: usize,
    seed: u64,
) -> Result<T, String> {
    let n_paths = np.max(1);
    let unit = cash_unit(s.notional.val(), n_paths);
    let amount = if unit == 1. {
        s.notional
    } else {
        s.notional / unit
    };
    let mut paths = Paths::new(s, factor, amount, std::convert::identity, reference);
    paths.prepare(s.rate, &s.vols);
    let mut total = AntitheticMean::new(false);
    for p in 0..n_paths {
        total.push(paths.evaluate(&s.spots, seed.wrapping_add(p as u64), None));
    }
    let mean = total.finish().map_err(|e| e.to_string())?;
    Ok(if unit == 1. { mean } else { mean * unit })
}

pub fn price_worst_of_autocallable<T: Real>(
    s: &WorstOfAutocallableSpec<T>,
    np: usize,
    seed: u64,
) -> Result<T, String> {
    TapeScope::rollback_on_err(|| {
        validate_dimensions(s)?;
        price_with_factor(
            s,
            chol(&s.correlation)?,
            s.spots.iter().map(|s| s.val()),
            np,
            seed,
        )
    })
}

pub fn price_worst_of_autocallable_aad(
    s: &WorstOfAutocallableSpec<f64>,
    np: usize,
    bins: usize,
    seed: u64,
) -> Result<AutocallableRiskReport, String> {
    price_aad(s, &s.spots, np, bins, seed)
}

fn price_aad(
    s: &WorstOfAutocallableSpec<f64>,
    reference: &[f64],
    np: usize,
    bins: usize,
    seed: u64,
) -> Result<AutocallableRiskReport, String> {
    type D = ql_ad::Dual<16>;
    let n = validate_dimensions(s)?;
    let pairs = n * (n - 1) / 2;
    let corr_start = 2 * n + 1;
    let total_lanes = corr_start + pairs;
    let n_paths = np.max(1);
    let n_bins = bin_count(n_paths, bins, pairs)?;
    let unit = cash_unit(s.notional, n_paths);
    let mut paths = Paths::new(
        s,
        vec![D::zero(); n * n],
        D::from_f64(s.notional / unit),
        D::from_f64,
        reference.iter().copied(),
    );
    let mut timing = CallTiming::new(&s.observation_times, n_paths);
    let mut all_d = vec![0.0; total_lanes];
    let mut price = 0.0;
    let mut moments = MonteCarloMoments::default();
    let mut bin_cega = vec![0.0; n_bins * pairs];
    let mut bin_counts = vec![0usize; n_bins];
    let mut spots = vec![D::from_f64(0.0); n];
    let mut vols = vec![D::from_f64(0.0); n];
    for chunk_base in (0..total_lanes).step_by(16) {
        let mk = |v: f64, g: Option<usize>| {
            let mut d = [0.0; 16];
            if let Some(idx) = g
                && idx >= chunk_base
                && idx < chunk_base + 16
            {
                // Use a relative perturbation, floored at the smallest normal
                // unit so a subnormal spot can still carry a full gradient.
                d[idx - chunk_base] = if idx < n && paths.fixings[idx].rescale {
                    v.max(f64::MIN_POSITIVE)
                } else {
                    1.
                };
            }
            D { val: v, d }
        };
        for (i, &v) in s.spots.iter().enumerate() {
            spots[i] = mk(v, Some(i));
        }
        for (i, &v) in s.vols.iter().enumerate() {
            vols[i] = mk(v, Some(n + i));
        }
        let rate = mk(s.rate, Some(2 * n));
        chol_recurrence(
            n,
            |i, j| {
                let lane = (i != j).then(|| corr_start + i * (i - 1) / 2 + j);
                mk(s.correlation[i][j], lane)
            },
            &mut paths.factor,
        )?;
        paths.prepare(rate, &vols);
        let mut total = AntitheticMean::new(false);
        for p in 0..n_paths {
            let pv = paths.evaluate(
                &spots,
                seed.wrapping_add(p as u64),
                (chunk_base == 0).then_some(&mut timing),
            );
            total.push(pv);
            let b = p * n_bins / n_paths;
            if chunk_base == 0 {
                let _ = moments.push(pv.val);
                bin_counts[b] += 1;
            }
            for lane in corr_start.max(chunk_base)..total_lanes.min(chunk_base + 16) {
                let pair = lane - corr_start;
                bin_cega[b * pairs + pair] += pv.d[lane - chunk_base];
            }
        }
        let out = total.finish_with_reciprocal().map_err(|e| e.to_string())?;
        if chunk_base == 0 {
            price = out.val;
        }
        for offset in 0..16 {
            if chunk_base + offset < total_lanes {
                all_d[chunk_base + offset] = out.d[offset];
            }
        }
    }
    let (call_probs, expected_life) = timing.finish(n_paths);
    for (i, fixing) in paths.fixings.iter().enumerate() {
        if fixing.rescale {
            all_d[i] /= s.spots[i].max(f64::MIN_POSITIVE);
        }
    }
    let (corr_cega, corr_cega_stderr) = correlation_risk(
        n,
        &bin_counts,
        |pair| all_d[corr_start + pair],
        |bin, pair| bin_cega[bin * pairs + pair],
    );
    Ok(AutocallableRiskReport {
        price,
        stderr: price_stderr(&moments, n_paths),
        autocall_probabilities: call_probs,
        expected_life,
        spot_deltas: all_d[0..n].to_vec(),
        vegas: all_d[n..(2 * n)].to_vec(),
        rate_rho: all_d[2 * n],
        corr_cega,
        corr_cega_stderr,
    }
    .in_cash(unit))
}

pub fn price_worst_of_autocallable_typed<T: Real>(
    s: &WorstOfAutocallableSpec<T>,
    np: usize,
    seed: u64,
) -> Result<T, AutocallableError> {
    price_worst_of_autocallable(s, np, seed).map_err(AutocallableError::InvalidInput)
}

pub fn price_worst_of_autocallable_aad_typed(
    s: &WorstOfAutocallableSpec<f64>,
    np: usize,
    bins: usize,
    seed: u64,
) -> Result<AutocallableRiskReport, AutocallableError> {
    price_worst_of_autocallable_aad(s, np, bins, seed).map_err(AutocallableError::InvalidInput)
}

fn validate_finite_spec_f64(s: &WorstOfAutocallableSpec<f64>) -> Result<usize, AutocallableError> {
    let n = validate_dimensions(s).map_err(AutocallableError::InvalidInput)?;
    let scalars_ok = [
        s.notional,
        s.rate,
        s.knock_in_barrier,
        s.put_strike,
        s.smoothing_half_width,
        s.smooth_min_temp,
    ]
    .iter()
    .all(|x| x.is_finite());
    let vecs_ok = s.spots.iter().all(|x| x.is_finite())
        && s.vols.iter().all(|x| x.is_finite())
        && s.divs.iter().all(|x| x.is_finite())
        && s.observation_times.iter().all(|x| x.is_finite())
        && s.autocall_barriers.iter().all(|x| x.is_finite())
        && s.redemption_bonuses.iter().all(|x| x.is_finite())
        && s.coupon_barriers.iter().all(|x| x.is_finite())
        && s.coupon_rates.iter().all(|x| x.is_finite())
        && s.correlation
            .iter()
            .all(|row| row.iter().all(|x| x.is_finite()));
    if !scalars_ok || !vecs_ok {
        return Err(AutocallableError::InvalidInput(
            "non-finite autocallable input".into(),
        ));
    }
    Ok(n)
}

/// Prices a worst-of autocallable and computes all `N` spot deltas, `N` vegas,
/// rate rho, and `N(N-1)/2` symmetric correlation sensitivities (through Cholesky)
/// in ONE single Monte Carlo sweep using prefix-marked reverse-mode `ArenaTape`,
/// returning both the risk report and tape-memory diagnostics.
pub fn price_worst_of_autocallable_reverse_aad_with_diagnostics(
    s: &WorstOfAutocallableSpec<f64>,
    np: usize,
    bins: usize,
    seed: u64,
) -> Result<AutocallableReverseAadDiagnostics, AutocallableError> {
    price_reverse_aad(s, &s.spots, np, bins, seed)
}

fn price_reverse_aad(
    s: &WorstOfAutocallableSpec<f64>,
    reference: &[f64],
    np: usize,
    bins: usize,
    seed: u64,
) -> Result<AutocallableReverseAadDiagnostics, AutocallableError> {
    type V = TapeVar<f64>;
    let n = validate_finite_spec_f64(s)?;
    let n_paths = np.max(1);
    let unit = cash_unit(s.notional, n_paths);
    let mut timing = CallTiming::new(&s.observation_times, n_paths);
    let adj_weight = if timing.time_unit == 1. {
        1.
    } else {
        1. / n_paths as f64
    };
    let _guard = TapeScope::guard();

    let mut spots = Vec::with_capacity(n);
    let mut vols = Vec::with_capacity(n);
    let mut corr_vars = Vec::with_capacity(n * (n - 1) / 2);
    let rate = TapeScope::with_active(|tape| {
        for &v in &s.spots {
            spots.push(tape.variable(v));
        }
        for &v in &s.vols {
            vols.push(tape.variable(v));
        }
        let r = tape.variable(s.rate);
        for (i, row) in s.correlation.iter().enumerate() {
            for &entry in &row[..i] {
                corr_vars.push(tape.variable(entry));
            }
        }
        r
    });

    let mut paths = Paths::new(
        s,
        vec![V::zero(); n * n],
        V::from_f64(s.notional / unit),
        V::from_f64,
        reference.iter().copied(),
    );
    chol_recurrence(
        n,
        |i, j| {
            if i == j {
                V::from_f64(s.correlation[i][i])
            } else {
                corr_vars[i * (i - 1) / 2 + j]
            }
        },
        &mut paths.factor,
    )
    .map_err(AutocallableError::InvalidInput)?;
    paths.prepare(rate, &vols);

    let mark = TapeScope::with_active(|tape| {
        tape.set_mark();
        tape.mark()
    });

    let mut total_pv = AntitheticMean::new(false);
    let mut moments = MonteCarloMoments::default();
    let n_bins = bin_count(n_paths, bins, mark).map_err(AutocallableError::InvalidInput)?;
    let mut bin_counts = vec![0usize; n_bins];
    let mut bin_mark_adj = vec![vec![0.0; mark]; n_bins];
    let mut adj_scratch: Vec<f64> = Vec::new();
    let mut peak_tape_len = mark;

    for p in 0..n_paths {
        let pv = paths.evaluate(&spots, seed.wrapping_add(p as u64), Some(&mut timing));
        let pv_val = pv.val();
        total_pv.push(pv_val);
        let _ = moments.push(pv_val);
        let b = p * n_bins / n_paths;
        bin_counts[b] += 1;

        TapeScope::with_active(|tape| {
            let cur_len = tape.len();
            if cur_len > peak_tape_len {
                peak_tape_len = cur_len;
            }
            if pv.idx != CONST_IDX && (pv.idx as usize) < cur_len {
                if adj_scratch.len() < cur_len {
                    adj_scratch.resize(cur_len, 0.0);
                }
                adj_scratch[..cur_len].fill(0.0);
                adj_scratch[pv.idx as usize] = adj_weight;
                tape.propagate_to_mark(&mut adj_scratch[..cur_len]);
                let acc = &mut bin_mark_adj[b];
                for (dst, &src) in acc.iter_mut().zip(&adj_scratch[..mark]) {
                    *dst += src;
                }
            }
            tape.rewind_to_mark();
        });
    }

    let mut total_adj = vec![0.0; mark];
    TapeScope::with_active(|tape| {
        for adjoints in &mut bin_mark_adj {
            tape.propagate_mark_to_start(adjoints);
            for (dst, &src) in total_adj.iter_mut().zip(adjoints.iter()) {
                *dst += src;
            }
        }
    });

    let inv_n = 1. / (n_paths as f64 * adj_weight);
    let price = total_pv
        .finish_with_reciprocal()
        .map_err(|e| AutocallableError::InvalidInput(e.to_string()))?;
    let (call_probs, expected_life) = timing.finish(n_paths);
    let spot_deltas: Vec<f64> = spots
        .iter()
        .map(|v| total_adj[v.idx as usize] * inv_n)
        .collect();
    let vegas: Vec<f64> = vols
        .iter()
        .map(|v| total_adj[v.idx as usize] * inv_n)
        .collect();
    let rate_rho = total_adj[rate.idx as usize] * inv_n;

    let (corr_cega, corr_cega_stderr) = correlation_risk(
        n,
        &bin_counts,
        |pair| total_adj[corr_vars[pair].idx as usize] * inv_n,
        |bin, pair| bin_mark_adj[bin][corr_vars[pair].idx as usize] / adj_weight,
    );
    let report = AutocallableRiskReport {
        price,
        stderr: price_stderr(&moments, n_paths),
        autocall_probabilities: call_probs,
        expected_life,
        spot_deltas,
        vegas,
        rate_rho,
        corr_cega,
        corr_cega_stderr,
    }
    .in_cash(unit);
    if !report.all_finite() {
        return Err(AutocallableError::InvalidInput(
            "non-finite autocallable reverse-AAD output".into(),
        ));
    }

    Ok(AutocallableReverseAadDiagnostics {
        report,
        prefix_tape_len: mark,
        peak_tape_len,
    })
}

/// Prices a worst-of autocallable and computes all `N` spot deltas, `N` vegas,
/// rate rho, and `N(N-1)/2` symmetric correlation sensitivities (through Cholesky)
/// in ONE single Monte Carlo sweep using prefix-marked reverse-mode `ArenaTape`.
pub fn price_worst_of_autocallable_reverse_aad_typed(
    s: &WorstOfAutocallableSpec<f64>,
    np: usize,
    bins: usize,
    seed: u64,
) -> Result<AutocallableRiskReport, AutocallableError> {
    price_worst_of_autocallable_reverse_aad_with_diagnostics(s, np, bins, seed).map(|d| d.report)
}

fn validate_checked_autocallable<T: Real>(
    s: &WorstOfAutocallableSpec<T>,
    paths: usize,
) -> Result<Vec<T>, String> {
    let n = validate_dimensions(s)?;
    let m = s.observation_times.len();
    if paths == 0
        || !s.smoothing_half_width.is_finite()
        || s.smoothing_half_width < 0.0
        || !s.smooth_min_temp.is_finite()
        || s.smooth_min_temp < 0.0
        || s.observation_times
            .iter()
            .any(|t| !t.is_finite() || *t <= 0.0)
        || s.observation_times.windows(2).any(|w| w[1] <= w[0])
        || [s.notional, s.rate, s.knock_in_barrier, s.put_strike]
            .iter()
            .any(|x| !x.all_lanes_finite())
        || s.notional.val() < 0.0
        || s.knock_in_barrier.val() < 0.0
        || s.put_strike.val() < 0.0
        || s.spots
            .iter()
            .any(|x| !x.all_lanes_finite() || x.val() <= 0.0)
        || s.vols
            .iter()
            .any(|x| !x.all_lanes_finite() || x.val() < 0.0)
        || s.divs.iter().any(|x| !x.all_lanes_finite())
        || [
            &s.autocall_barriers,
            &s.redemption_bonuses,
            &s.coupon_barriers,
            &s.coupon_rates,
        ]
        .iter()
        .any(|xs| xs.len() != m || xs.iter().any(|x| !x.all_lanes_finite()))
    {
        return Err("invalid autocallable inputs".into());
    }
    for i in 0..n {
        if s.correlation[i][i].val() != 1.0 {
            return Err("correlation diagonal must be one".into());
        }
        for j in 0..n {
            let x = s.correlation[i][j];
            if !x.all_lanes_finite() || x.val().abs() > 1.0 || x.val() != s.correlation[j][i].val()
            {
                return Err("finite symmetric correlation required".into());
            }
        }
    }
    let factor = chol(&s.correlation)?;
    if factor.iter().any(|x| !x.all_lanes_finite()) {
        return Err("non-finite correlation factor".into());
    }
    Ok(factor)
}

/// Strict service boundary. Correlation tangents follow the legacy lower-triangle extension.
pub fn try_price_worst_of_autocallable<T: Real>(
    s: &WorstOfAutocallableSpec<T>,
    paths: usize,
    seed: u64,
) -> Result<T, String> {
    checked_price(s, s.spots.iter().map(|s| s.val()), paths, seed)
}

/// Reprice against fixed initial asset levels, including after a quote bump.
/// The reference is passive under AD and ordered like the current spots.
pub fn try_price_worst_of_autocallable_with_reference<T: Real>(
    s: &WorstOfAutocallableSpec<T>,
    reference: &[f64],
    paths: usize,
    seed: u64,
) -> Result<T, AutocallableError> {
    validate_reference(s.spots.len(), reference)?;
    checked_price(s, reference.iter().copied(), paths, seed)
        .map_err(AutocallableError::InvalidInput)
}

fn checked_price<T: Real>(
    s: &WorstOfAutocallableSpec<T>,
    reference: impl Iterator<Item = f64>,
    paths: usize,
    seed: u64,
) -> Result<T, String> {
    TapeScope::rollback_on_err(|| {
        let factor = validate_checked_autocallable(s, paths)?;
        let price = price_with_factor(s, factor, reference, paths, seed)?;
        if !price.all_lanes_finite() {
            return Err("non-finite autocallable price".into());
        }
        Ok(price)
    })
}

/// Strict counterpart of the legacy symmetric-correlation AAD report.
pub fn try_price_worst_of_autocallable_aad(
    s: &WorstOfAutocallableSpec<f64>,
    paths: usize,
    bins: usize,
    seed: u64,
) -> Result<AutocallableRiskReport, String> {
    checked_aad(s, &s.spots, paths, bins, seed)
}

/// Forward-mode sensitivities against the specified initial asset levels.
pub fn try_price_worst_of_autocallable_aad_with_reference(
    s: &WorstOfAutocallableSpec<f64>,
    reference: &[f64],
    paths: usize,
    bins: usize,
    seed: u64,
) -> Result<AutocallableRiskReport, AutocallableError> {
    validate_reference(s.spots.len(), reference)?;
    checked_aad(s, reference, paths, bins, seed).map_err(AutocallableError::InvalidInput)
}

fn checked_aad(
    s: &WorstOfAutocallableSpec<f64>,
    reference: &[f64],
    paths: usize,
    bins: usize,
    seed: u64,
) -> Result<AutocallableRiskReport, String> {
    validate_checked_autocallable(s, paths)?;
    if bins == 0 {
        return Err("positive bin count required".into());
    }
    let report = price_aad(s, reference, paths, bins, seed)?;
    if !report.all_finite() {
        return Err("non-finite autocallable AAD output".into());
    }
    Ok(report)
}

/// Strict typed counterpart of [`price_worst_of_autocallable`] with tape rollback on error.
pub fn try_price_worst_of_autocallable_typed<T: Real>(
    s: &WorstOfAutocallableSpec<T>,
    paths: usize,
    seed: u64,
) -> Result<T, AutocallableError> {
    try_price_worst_of_autocallable(s, paths, seed).map_err(AutocallableError::InvalidInput)
}

/// Strict typed counterpart of [`price_worst_of_autocallable_aad`].
pub fn try_price_worst_of_autocallable_aad_typed(
    s: &WorstOfAutocallableSpec<f64>,
    paths: usize,
    bins: usize,
    seed: u64,
) -> Result<AutocallableRiskReport, AutocallableError> {
    try_price_worst_of_autocallable_aad(s, paths, bins, seed)
        .map_err(AutocallableError::InvalidInput)
}

/// Strict checked counterpart of [`price_worst_of_autocallable_reverse_aad_with_diagnostics`].
pub fn try_price_worst_of_autocallable_reverse_aad_with_diagnostics(
    s: &WorstOfAutocallableSpec<f64>,
    paths: usize,
    bins: usize,
    seed: u64,
) -> Result<AutocallableReverseAadDiagnostics, AutocallableError> {
    try_price_worst_of_autocallable_reverse_aad_with_reference(s, &s.spots, paths, bins, seed)
}

/// Reverse-mode sensitivities and diagnostics against the specified initial asset levels.
pub fn try_price_worst_of_autocallable_reverse_aad_with_reference(
    s: &WorstOfAutocallableSpec<f64>,
    reference: &[f64],
    paths: usize,
    bins: usize,
    seed: u64,
) -> Result<AutocallableReverseAadDiagnostics, AutocallableError> {
    TapeScope::rollback_on_err(|| {
        validate_reference(s.spots.len(), reference)?;
        validate_checked_autocallable(s, paths).map_err(AutocallableError::InvalidInput)?;
        if bins == 0 {
            return Err(AutocallableError::InvalidInput(
                "positive bin count required".into(),
            ));
        }
        price_reverse_aad(s, reference, paths, bins, seed)
    })
}
