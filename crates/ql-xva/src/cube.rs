use ql_ad::Real;
use ql_curves::YieldTermStructure;
use ql_models::HullWhite1F;
#[derive(Clone, Debug, PartialEq)]
pub struct NettingSetSwap {
    pub notional: f64,
    pub fixed_rate: f64,
    pub payment_times: Vec<f64>,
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
    notional: T,
    fixed_payer: bool,
    coupons: Vec<AffineCoupon<T>>,
}

fn affine_swap_npv<T: Real>(swap: &AffineSwap<T>, r_t: T) -> T {
    if swap.coupons.is_empty() {
        return T::zero();
    }
    let mut fixed = T::zero();
    let mut last_zcb = T::zero();
    for coupon in &swap.coupons {
        let zcb = coupon.a * (-coupon.b * r_t).exp();
        fixed += coupon.fixed_weight * zcb;
        last_zcb = zcb;
    }
    let floating = T::one() - last_zcb;
    let v = if swap.fixed_payer {
        floating - fixed
    } else {
        fixed - floating
    };
    swap.notional * v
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
        let mut last = None;
        let mut last_zcb = None;
        for (i, &tm) in self.payment_times.iter().enumerate() {
            if tm > t {
                let zcb = model.zcb_price(curve, t, tm, r_t);
                fixed += T::from_f64(self.fixed_rate * self.accruals.get(i).copied().unwrap_or(1.))
                    * zcb;
                last = Some(tm);
                last_zcb = Some(zcb);
            }
        }
        let Some(_) = last else { return T::zero() };
        let floating = T::one() - last_zcb.expect("last payment bond price");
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
impl<T: Real> NpvCube<T> {
    pub fn new(ns: usize, times: Vec<f64>, paths: usize) -> Self {
        let nt = times.len();
        Self {
            n_netting_sets: ns,
            times,
            n_paths: paths,
            data: vec![T::zero(); ns * nt * paths],
        }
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
        times,
        n_paths,
        seed,
    )
}

/// Simulate one or more legally distinct netting sets.  Each `AsRef` item is
/// netted independently and occupies one cube slice.
fn simulate_hw1f_netting_sets_cube<T: Real, S: AsRef<[NettingSetSwap]>>(
    model: &HullWhite1F<T>,
    curve: &impl YieldTermStructure<T>,
    netting_sets: &[S],
    times: &[f64],
    n_paths: usize,
    seed: u64,
) -> NpvCube<T> {
    let mut c = NpvCube::new(netting_sets.len(), times.to_vec(), n_paths);
    let rng = ql_mc::PhiloxRng::new(seed);
    let mut step_terms = Vec::with_capacity(times.len());
    let mut prev = 0.0;
    for &tm in times {
        let dt = tm - prev;
        let e = (-model.a * dt).exp();
        let var = if model.a.val().abs() < 1e-10 {
            T::from_f64(dt)
        } else {
            (T::one() - e * e) / (model.a * T::from_f64(2.))
        };
        let sigma_std = model.sigma * var.sqrt();
        let b = model.b_factor(0., tm);
        let alpha =
            curve.instantaneous_forward(tm) + T::from_f64(0.5) * model.sigma * model.sigma * b * b;
        step_terms.push((e, sigma_std, alpha));
        prev = tm;
    }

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
        let mut x = [T::zero(), T::zero()];
        for (k, &(e, sigma_std, ref alpha)) in step_terms.iter().enumerate() {
            let normal = rng.normal4(pid as u64, k as u32)[0];
            for (lane, x_state) in x.iter_mut().enumerate() {
                let pth = 2 * pid + lane;
                if pth >= n_paths {
                    continue;
                }
                let sign = if lane == 0 { 1. } else { -1. };
                let z = T::from_f64(normal * sign);
                *x_state = e * *x_state + sigma_std * z;
                let r = *alpha + *x_state;
                for (ns, swaps) in affine_swaps.iter().enumerate() {
                    let net = swaps[k]
                        .iter()
                        .map(|swap| affine_swap_npv(swap, r))
                        .fold(T::zero(), |a, b| a + b);
                    c.time_slice_mut(ns, k)[pth] = net;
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
    simulate_hw1f_netting_sets_cube(model, curve, netting_sets, times, n_paths, seed)
}
