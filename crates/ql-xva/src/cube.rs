use ql_ad::{Real, TapeScope};
use ql_curves::YieldTermStructure;
use ql_models::HullWhite1F;

#[derive(Clone, Debug, PartialEq)]
pub enum CubeError {
    InvalidTimeGrid,
    InvalidPathCount,
    DimensionOverflow,
    NonFiniteInput(String),
    InvalidSwap(String),
    InvalidParameter(String),
}

impl std::fmt::Display for CubeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidTimeGrid => {
                f.write_str("cube times must be finite, non-negative and strictly increasing")
            }
            Self::InvalidPathCount => f.write_str("cube path count must be positive"),
            Self::DimensionOverflow => f.write_str("cube dimensions overflow addressable storage"),
            Self::NonFiniteInput(name) => write!(f, "non-finite cube input: {name}"),
            Self::InvalidSwap(name) => write!(f, "invalid swap: {name}"),
            Self::InvalidParameter(name) => write!(f, "invalid cube parameter: {name}"),
        }
    }
}

impl std::error::Error for CubeError {}

pub(crate) fn hw_variance_factor<T: Real>(a: T, t: T) -> T {
    t * ql_math::ou_moments::decay_ratio(a * (t * 2.0))
}
// Exact opposite positions cancel on every path. Keep the trade slots for
// validation, event times, Euler allocation and gross capital add-ons. Their
// separate reverse sweeps can otherwise swamp another trade's market risk.
pub(crate) struct OffsetPairs(Vec<bool>);
impl OffsetPairs {
    pub(crate) fn find<C: PartialEq>(
        trades: &[C],
        describe: impl Fn(&C) -> Option<(C, f64, f64, bool)>,
    ) -> Self {
        let mut matched = vec![false; trades.len()];
        if trades.len() < 2 {
            return Self(matched);
        }
        let mut pending = std::collections::HashMap::<_, Vec<(usize, C)>>::new();
        for (i, t) in trades.iter().enumerate() {
            // The lookup only narrows candidates. Full contract equality
            // after stripping direction is required, including both legs.
            let Some((terms, size, tag, sign)) = describe(t) else {
                continue;
            };
            let bits = |x: f64| if x == 0. { 0 } else { x.to_bits() };
            let key = |sign| (bits(size), bits(tag), sign);
            if let Some(group) = pending.get_mut(&key(!sign))
                && let Some(j) = group.iter().rposition(|(_, other)| *other == terms)
            {
                matched[group.swap_remove(j).0] = true;
                matched[i] = true;
            } else {
                pending.entry(key(sign)).or_default().push((i, terms));
            }
        }
        Self(matched)
    }
    pub(crate) fn swaps(trades: &[NettingSetSwap]) -> Self {
        Self::find(trades, |s| {
            let mut terms = s.clone();
            let sign = s.is_payer ^ (s.notional < 0.);
            terms.is_payer = false;
            terms.notional = s.notional.abs();
            Some((terms, s.notional.abs(), s.fixed_rate, sign))
        })
    }
    #[inline]
    pub(crate) fn keep(&self, i: usize) -> bool {
        !self.0[i]
    }
    #[inline]
    pub(crate) fn net<T: Real>(&self, i: usize, x: T) -> T {
        if self.keep(i) || !x.all_lanes_finite() {
            x
        } else {
            T::zero()
        }
    }
}

/// Legacy Hull–White swap proxy. Each horizon starts with a par
/// floating leg, including between coupon dates. Use the CAM cube
/// for valuations that retain the last reset on simulated paths.
#[derive(Clone, Debug, PartialEq)]
pub struct NettingSetSwap {
    pub notional: f64,
    pub fixed_rate: f64,
    pub payment_times: Vec<f64>,
    /// Checked simulations require one accrual fraction per payment.
    pub accruals: Vec<f64>,
    pub is_payer: bool,
}

#[derive(Clone, Debug)]
struct AffineCoupon<T: Real> {
    fixed_weight: T,
    a: T,
    b: T,
}

#[derive(Clone, Debug)]
struct AffineSwap<T: Real> {
    end: f64,
    notional: T,
    fixed_payer: bool,
    coupons: Vec<AffineCoupon<T>>,
}

// Switch below one tenth of a basis point of accrued interest.
pub(crate) const SMALL_INTEREST: f64 = 1e-5;
// A rounded affine bond can be 1 even when its interest is material.
fn floating_value<T: Real>(
    model: &HullWhite1F<T>,
    curve: &impl YieldTermStructure<T>,
    t: f64,
    end: f64,
    discount: T,
    rate: impl FnOnce() -> T,
) -> T {
    if (1. - discount.val()).abs() > SMALL_INTEREST || !discount.all_lanes_finite() {
        return T::one() - discount;
    }
    let carry = if let Some(r) = curve.flat_zero_rate() {
        r * (end - t)
    } else {
        ql_curves::log_discount_ratio(
            curve,
            t,
            curve.discount_factor(t),
            end,
            curve.discount_factor(end),
        )
    };
    let b = model.b_factor(t, end);
    let variance = hw_variance_factor(model.a, T::from_f64(t)) * model.sigma * model.sigma;
    let growth = carry + b * (rate() - curve.instantaneous_forward(t) + variance * b * 0.5);
    -(-growth).exp_m1()
}

/// Evaluate the two antithetic affine states while sharing the deterministic
/// exponential factor for each coupon.  The reciprocal is the exact AD
/// counterpart of the second antithetic exponential and avoids a second
/// `exp` call in the path hot loop.
fn affine_swap_npv_antithetic<T: Real>(
    swap: &AffineSwap<T>,
    alpha: T,
    x: T,
    model: &HullWhite1F<T>,
    curve: &impl YieldTermStructure<T>,
    t: f64,
) -> (T, T) {
    if swap.coupons.is_empty() {
        return (T::zero(), T::zero());
    }
    let mut fixed_plus = T::zero();
    let mut fixed_minus = T::zero();
    let mut last_plus = T::zero();
    let mut last_minus = T::zero();
    for coupon in &swap.coupons {
        let a_tilde = coupon.a * (-coupon.b * alpha).exp();
        let u = (-coupon.b * x).exp();
        let z_plus = a_tilde * u;
        let z_minus = a_tilde / u;
        fixed_plus += coupon.fixed_weight * z_plus;
        fixed_minus += coupon.fixed_weight * z_minus;
        last_plus = z_plus;
        last_minus = z_minus;
    }
    let floating_plus = floating_value(model, curve, t, swap.end, last_plus, || alpha + x);
    let floating_minus = floating_value(model, curve, t, swap.end, last_minus, || alpha - x);
    if swap.fixed_payer {
        (
            swap.notional * (floating_plus - fixed_plus),
            swap.notional * (floating_minus - fixed_minus),
        )
    } else {
        (
            swap.notional * (fixed_plus - floating_plus),
            swap.notional * (fixed_minus - floating_minus),
        )
    }
}
impl NettingSetSwap {
    pub fn npv_at<T: Real>(
        &self,
        model: &HullWhite1F<T>,
        curve: &impl YieldTermStructure<T>,
        t: f64,
        r_t: T,
    ) -> T {
        let mut fixed = T::zero();
        let mut last_zcb = None;
        for (i, &tm) in self.payment_times.iter().enumerate() {
            if tm > t {
                let zcb = model.zcb_price(curve, t, tm, r_t);
                fixed += T::from_f64(self.fixed_rate * self.accruals.get(i).copied().unwrap_or(1.))
                    * zcb;
                last_zcb = Some((tm, zcb));
            }
        }
        let Some((end, last)) = last_zcb else {
            return T::zero();
        };
        let floating = floating_value(model, curve, t, end, last, || r_t);
        let v = if self.is_payer {
            floating - fixed
        } else {
            fixed - floating
        };
        T::from_f64(self.notional) * v
    }
}
#[derive(Clone, Debug, PartialEq)]
pub struct NpvCube<T: Real = f64> {
    pub n_netting_sets: usize,
    pub times: Vec<f64>,
    pub n_paths: usize,
    pub data: Vec<T>,
}

/// Allocate a rectangular path buffer with checked element and byte counts.
pub(crate) fn path_buffer<T: Real>(
    times: usize,
    paths: usize,
    components: usize,
    initial: T,
) -> Result<Vec<T>, CubeError> {
    let len =
        NpvCube::<T>::data_len(components, times, paths).ok_or(CubeError::DimensionOverflow)?;
    let mut data = Vec::new();
    data.try_reserve_exact(len)
        .map_err(|_| CubeError::DimensionOverflow)?;
    data.resize(len, initial);
    Ok(data)
}

pub(crate) fn valid_exposure_times(times: &[f64]) -> bool {
    !times.is_empty()
        && times.iter().all(|t| t.is_finite() && *t >= 0.0)
        && times.windows(2).all(|w| w[0] < w[1])
}

impl<T: Real> NpvCube<T> {
    pub(crate) fn data_len(ns: usize, times: usize, paths: usize) -> Option<usize> {
        ns.checked_mul(times)?.checked_mul(paths)
    }

    fn allocate(ns: usize, times: Vec<f64>, paths: usize) -> Result<Self, CubeError> {
        let data = path_buffer(times.len(), paths, ns, T::zero())?;
        Ok(Self {
            n_netting_sets: ns,
            times,
            n_paths: paths,
            data,
        })
    }

    pub fn new(ns: usize, times: Vec<f64>, paths: usize) -> Self {
        Self::allocate(ns, times, paths).expect("NpvCube dimensions overflow")
    }

    pub fn try_new(ns: usize, times: Vec<f64>, paths: usize) -> Result<Self, CubeError> {
        if ns == 0 || paths == 0 {
            return Err(CubeError::InvalidPathCount);
        }
        if !valid_exposure_times(&times) {
            return Err(CubeError::InvalidTimeGrid);
        }
        Self::allocate(ns, times, paths)
    }
    pub fn get(&self, ns: usize, time: usize, path: usize) -> T {
        assert!(ns < self.n_netting_sets, "netting-set index out of bounds");
        assert!(time < self.times.len(), "time index out of bounds");
        assert!(path < self.n_paths, "path index out of bounds");
        self.data[(ns * self.times.len() + time) * self.n_paths + path]
    }
    pub fn set(&mut self, ns: usize, time: usize, path: usize, v: T) {
        assert!(ns < self.n_netting_sets, "netting-set index out of bounds");
        assert!(time < self.times.len(), "time index out of bounds");
        assert!(path < self.n_paths, "path index out of bounds");
        let k = (ns * self.times.len() + time) * self.n_paths + path;
        self.data[k] = v
    }
    /// Returns one contiguous path slice for a netting-set/time pair.
    ///
    /// Exposure aggregation is path-major within each slice, so callers in
    /// XVA hot paths can iterate directly without recomputing the flattened
    /// `(netting_set * time + time) * path` index for every value.
    #[inline]
    pub fn time_slice(&self, ns: usize, time: usize) -> &[T] {
        assert!(ns < self.n_netting_sets, "netting-set index out of bounds");
        assert!(time < self.times.len(), "time index out of bounds");
        let start = (ns * self.times.len() + time) * self.n_paths;
        &self.data[start..start + self.n_paths]
    }

    #[inline]
    pub fn time_slice_mut(&mut self, ns: usize, time: usize) -> &mut [T] {
        assert!(ns < self.n_netting_sets, "netting-set index out of bounds");
        assert!(time < self.times.len(), "time index out of bounds");
        let start = (ns * self.times.len() + time) * self.n_paths;
        &mut self.data[start..start + self.n_paths]
    }
}
pub fn simulate_hw1f_exposure_cube<T: Real>(
    model: &HullWhite1F<T>,
    curve: &impl YieldTermStructure<T>,
    swaps: &[NettingSetSwap],
    times: &[f64],
    n_paths: usize,
    seed: u64,
) -> NpvCube<T> {
    // The slice is one legal netting set.  Its trades are netted before the
    // exposure profile is written to the cube.
    simulate_hw1f_netting_sets_cube(
        model,
        curve,
        std::slice::from_ref(&swaps),
        NpvCube::new(1, times.to_vec(), n_paths),
        seed,
    )
}

fn try_simulate_hw1f_sets<T: Real, S: AsRef<[NettingSetSwap]>>(
    model: &HullWhite1F<T>,
    curve: &impl YieldTermStructure<T>,
    netting_sets: &[S],
    times: &[f64],
    n_paths: usize,
    seed: u64,
) -> Result<NpvCube<T>, CubeError> {
    TapeScope::rollback_on_err(|| {
        if netting_sets.is_empty() {
            return Err(CubeError::InvalidPathCount);
        }
        if !model.a.all_lanes_finite() || !model.sigma.all_lanes_finite() {
            return Err(CubeError::NonFiniteInput("Hull-White parameters".into()));
        }
        if model.a.val() < 0.0 || model.sigma.val() < 0.0 {
            return Err(CubeError::InvalidParameter(
                "negative Hull-White parameter".into(),
            ));
        }
        for swap in netting_sets.iter().flat_map(AsRef::as_ref) {
            if !swap.notional.is_finite() || !swap.fixed_rate.is_finite() {
                return Err(CubeError::NonFiniteInput("swap notional/rate".into()));
            }
            if swap.payment_times.len() != swap.accruals.len()
                || swap
                    .payment_times
                    .iter()
                    .any(|t| !t.is_finite() || *t < 0.0)
                || swap.payment_times.windows(2).any(|w| w[1] <= w[0])
                || swap.accruals.iter().any(|x| !x.is_finite() || *x < 0.0)
            {
                return Err(CubeError::InvalidSwap("payment times/accruals".into()));
            }
        }
        let cube = NpvCube::try_new(netting_sets.len(), times.to_vec(), n_paths)?;
        let cube = simulate_hw1f_netting_sets_cube(model, curve, netting_sets, cube, seed);
        if cube.data.iter().any(|x| !x.all_lanes_finite()) {
            return Err(CubeError::NonFiniteInput("simulated cube".into()));
        }
        Ok(cube)
    })
}

/// Checked constructor for a single-netting-set exposure cube.
pub fn try_simulate_hw1f_exposure_cube<T: Real>(
    model: &HullWhite1F<T>,
    curve: &impl YieldTermStructure<T>,
    swaps: &[NettingSetSwap],
    times: &[f64],
    n_paths: usize,
    seed: u64,
) -> Result<NpvCube<T>, CubeError> {
    try_simulate_hw1f_sets(
        model,
        curve,
        std::slice::from_ref(&swaps),
        times,
        n_paths,
        seed,
    )
}

pub(crate) fn hw_step_terms<T: Real>(
    model: &HullWhite1F<T>,
    curve: &impl YieldTermStructure<T>,
    times: &[f64],
) -> Vec<(T, T, T)> {
    let mut step_terms = Vec::with_capacity(times.len());
    let mut prev = 0.0;
    for &tm in times {
        let dt = tm - prev;
        let e = (-model.a * dt).exp();
        let var = hw_variance_factor(model.a, T::from_f64(dt));
        let sigma_std = model.sigma * var.sqrt();
        let b = model.b_factor(0., tm);
        let alpha =
            curve.instantaneous_forward(tm) + T::from_f64(0.5) * model.sigma * model.sigma * b * b;
        step_terms.push((e, sigma_std, alpha));
        prev = tm;
    }

    step_terms
}

/// Simulate one or more legally distinct netting sets.  Each `AsRef` item is
/// netted independently and occupies one cube slice.
fn simulate_hw1f_netting_sets_cube<T: Real, S: AsRef<[NettingSetSwap]>>(
    model: &HullWhite1F<T>,
    curve: &impl YieldTermStructure<T>,
    netting_sets: &[S],
    mut c: NpvCube<T>,
    seed: u64,
) -> NpvCube<T> {
    let times = &c.times;
    let n_paths = c.n_paths;
    let rng = ql_mc::PhiloxRng::new(seed);
    let step_terms = hw_step_terms(model, curve, times);
    let pairs: Vec<_> = netting_sets
        .iter()
        .map(|ns| OffsetPairs::swaps(ns.as_ref()))
        .collect();

    // All terms depending only on the time step, netting set, and swap are
    // built once.  Path simulation only evaluates the affine state factor.
    let affine_swaps: Vec<Vec<Vec<AffineSwap<T>>>> = netting_sets
        .iter()
        .map(|set| {
            let swaps = set.as_ref();
            times
                .iter()
                .map(|&t| {
                    swaps
                        .iter()
                        .map(|swap| {
                            let coupons = swap
                                .payment_times
                                .iter()
                                .enumerate()
                                .filter_map(|(i, &tm)| {
                                    if tm <= t {
                                        return None;
                                    }
                                    let (a, b) = model.zcb_affine_coeffs(curve, t, tm);
                                    Some(AffineCoupon {
                                        fixed_weight: T::from_f64(
                                            swap.fixed_rate
                                                * swap.accruals.get(i).copied().unwrap_or(1.0),
                                        ),
                                        a,
                                        b,
                                    })
                                })
                                .collect();
                            AffineSwap {
                                end: swap.payment_times.last().copied().unwrap_or(t),
                                notional: T::from_f64(swap.notional),
                                fixed_payer: swap.is_payer,
                                coupons,
                            }
                        })
                        .collect()
                })
                .collect()
        })
        .collect();

    for pid in 0..n_paths.div_ceil(2) {
        let mut x = T::zero();
        for (k, &(e, sigma_std, ref alpha)) in step_terms.iter().enumerate() {
            let normal = rng.normal4(pid as u64, k as u32)[0];
            x = e * x + sigma_std * T::from_f64(normal);
            let plus_path = 2 * pid;
            let minus_path = plus_path + 1;
            for (ns, swaps) in affine_swaps.iter().enumerate() {
                let mut net_plus = T::zero();
                let mut net_minus = T::zero();
                for (i, swap) in swaps[k].iter().enumerate() {
                    let (plus, minus) =
                        affine_swap_npv_antithetic(swap, *alpha, x, model, curve, c.times[k]);
                    net_plus += pairs[ns].net(i, plus);
                    net_minus += pairs[ns].net(i, minus);
                }
                let slice = c.time_slice_mut(ns, k);
                if plus_path < n_paths {
                    slice[plus_path] = net_plus;
                }
                if minus_path < n_paths {
                    slice[minus_path] = net_minus;
                }
            }
        }
    }
    c
}

/// Simulate several legally distinct netting sets.  Each inner vector is
/// netted independently and occupies one cube slice.
pub fn simulate_hw1f_multi_netting_set_cube<T: Real>(
    model: &HullWhite1F<T>,
    curve: &impl YieldTermStructure<T>,
    netting_sets: &[Vec<NettingSetSwap>],
    times: &[f64],
    n_paths: usize,
    seed: u64,
) -> NpvCube<T> {
    simulate_hw1f_netting_sets_cube(
        model,
        curve,
        netting_sets,
        NpvCube::new(netting_sets.len(), times.to_vec(), n_paths),
        seed,
    )
}

/// Checked multi-netting-set constructor.  Each inner vector is validated and
/// remains an independent legal netting set in the returned cube.
pub fn try_simulate_hw1f_multi_netting_set_cube<T: Real>(
    model: &HullWhite1F<T>,
    curve: &impl YieldTermStructure<T>,
    netting_sets: &[Vec<NettingSetSwap>],
    times: &[f64],
    n_paths: usize,
    seed: u64,
) -> Result<NpvCube<T>, CubeError> {
    try_simulate_hw1f_sets(model, curve, netting_sets, times, n_paths, seed)
}

/// Naming-compatible checked alias for callers that use the internal
/// netting-set terminology from the original simulator.
pub fn try_simulate_hw1f_netting_sets_cube<T: Real>(
    model: &HullWhite1F<T>,
    curve: &impl YieldTermStructure<T>,
    netting_sets: &[Vec<NettingSetSwap>],
    times: &[f64],
    n_paths: usize,
    seed: u64,
) -> Result<NpvCube<T>, CubeError> {
    try_simulate_hw1f_multi_netting_set_cube(model, curve, netting_sets, times, n_paths, seed)
}
