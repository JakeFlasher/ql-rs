use crate::LevyModel;
use ql_ad::Real;
use ql_instruments::OptionType;

fn coeff_put<T: Real>(a: T, b: T, n: usize, om: T) -> T {
    let c = a;
    let d = b.min_val(T::zero());
    if d.val() <= c.val() {
        return T::zero();
    }
    let angle = om * (d - a);
    let psi = if n == 0 { d - c } else { angle.sin() / om };
    let chi = (d.exp() * (angle.cos() + om * angle.sin()) - c.exp()) / (T::one() + om * om);
    (psi - chi) * 2.0 / (b - a)
}

#[allow(clippy::too_many_arguments)]
pub fn cos_levy_price<T: Real, M: LevyModel<T>>(
    model: &M,
    spot: T,
    strike: T,
    rate: T,
    div_yield: T,
    expiry: T,
    option_type: OptionType,
    n_terms: usize,
) -> T {
    cos_levy_price_strip(
        model,
        spot,
        &[strike],
        rate,
        div_yield,
        expiry,
        option_type,
        n_terms,
    )[0]
}

#[allow(clippy::too_many_arguments)]
pub fn cos_levy_price_strip<T: Real, M: LevyModel<T>>(
    model: &M,
    spot: T,
    strikes: &[T],
    rate: T,
    div_yield: T,
    expiry: T,
    option_type: OptionType,
    n_terms: usize,
) -> Vec<T> {
    if strikes.is_empty() {
        return Vec::new();
    }
    if expiry.val() <= 0.0 {
        return strikes
            .iter()
            .map(|&k| {
                if option_type.is_call() {
                    (spot - k).max_val(T::zero())
                } else {
                    (k - spot).max_val(T::zero())
                }
            })
            .collect();
    }
    let (c1, c2, c4) = model.cumulants(rate, div_yield, expiry);
    let width = T::from_f64(12.0) * (c2 + c4.max_val(T::zero()).sqrt()).sqrt();
    if width.val() < 1e-12 {
        let forward = spot * ((rate - div_yield) * expiry).exp();
        let discount = (-rate * expiry).exp();
        return strikes
            .iter()
            .map(|&k| {
                let intrinsic = if option_type.is_call() {
                    (forward - k).max_val(T::zero())
                } else {
                    (k - forward).max_val(T::zero())
                };
                discount * intrinsic
            })
            .collect();
    }
    // One grid covers every strike-shifted density and the exercise boundary.
    // Moving endpoints stay in T so the discretization has consistent Greeks.
    let mut a = T::zero();
    let mut b = T::zero();
    for &k in strikes {
        let center = (spot / k).ln() + c1;
        a = a.min_val(center - width);
        b = b.max_val(center + width);
    }
    let w = b - a;
    // Preserve the requested frequency resolution when the union is wider.
    let count = ((n_terms as f64 * (w / (width * 2.0)).val()).ceil() as usize).max(n_terms);
    let drift = rate - div_yield + model.martingale_compensator();
    let mut terms = Vec::with_capacity(count);
    for n in 0..count {
        let u = T::from_f64(n as f64 * std::f64::consts::PI) / w;
        let (re, im) = model.char_exponent(u);
        let amp = (re * expiry).exp();
        let phase = (im + u * drift) * expiry;
        terms.push((
            u,
            amp * phase.cos(),
            amp * phase.sin(),
            coeff_put(a, b, n, u),
        ));
    }
    let df_r = (-rate * expiry).exp();
    let spot_df_q = spot * (-div_yield * expiry).exp();
    strikes
        .iter()
        .map(|&k| {
            let x0 = (spot / k).ln();
            let mut sum = T::zero();
            for (n, &(u, pr, pi, coeff)) in terms.iter().enumerate() {
                let phase = u * (x0 - a);
                let term = (pr * phase.cos() - pi * phase.sin()) * coeff;
                sum += if n == 0 { term * 0.5 } else { term };
            }
            let put = k * df_r * sum;
            if option_type.is_call() {
                put + spot_df_q - k * df_r
            } else {
                put
            }
        })
        .collect()
}
