//! Last call/put exercise in the terminal-bond measure. Positive cancelled
//! cash after redemption gives a decreasing sum of redemption-bond ratios.
use crate::DatedCallableBondError as E;
use ql_ad::Real;
use ql_math::brent_solve;
#[derive(Clone, Copy)]
enum Region<T> {
    Never,
    Always,
    Single,
    Through(T),
}
struct Piece<T> {
    net: T,
    put: bool,
    negate: bool,
    region: Region<T>,
}
pub(crate) struct FinalExercise<T> {
    later: Vec<(T, T)>,
    sale_load: T,
    pieces: Vec<Piece<T>>,
}
fn finite<T: Real>(v: T) -> Result<T, E> {
    v.all_lanes_finite().then_some(v).ok_or(E::Numerical)
}
// log(sum(p_j exp((h-l_j)((h+l_j)/2-z))) / net). Use the difference
// from today's basket near par to preserve tiny but nonzero volatilities.
fn equation<T: Real>(cash: &[(T, T)], h: T, net: T, z: T) -> T {
    let e = |l: T| (h - l) * ((h + l) * 0.5 - z);
    let sum = cash.iter().fold(T::zero(), |s, &(p, _)| s + p);
    if sum.val() > 0.5 * net.val()
        && sum.val() < 1.5 * net.val()
        && cash.iter().all(|&(_, l)| e(l).val().abs() < 0.5)
    {
        return cash
            .iter()
            .fold((sum - net) / net, |s, &(p, l)| {
                s + (p / net) * e(l).exp_m1()
            })
            .ln_1p();
    }
    let term = |p: T, l: T| (p.ln() - net.ln()) + e(l);
    let max = cash
        .iter()
        .map(|&(p, l)| term(p, l).val())
        .fold(f64::NEG_INFINITY, f64::max);
    cash.iter()
        .fold(T::zero(), |s, &(p, l)| s + (term(p, l) - max).exp())
        .ln()
        + max
}
impl<T: Real> FinalExercise<T> {
    /// Each pair is unconditional PV and standardized terminal-measure loading.
    pub(crate) fn prepare(
        cash: &[(T, T)],
        sale: (T, T),
        call: Option<T>,
        put: Option<T>,
        grid_extent: f64,
        call_base: bool,
    ) -> Result<Option<Self>, E> {
        let (sale_pv, h) = sale;
        if !(sale_pv.all_lanes_finite() && sale_pv.val() > 0. && h.all_lanes_finite()) {
            return Err(E::Numerical);
        }
        let mut same = T::zero();
        let mut later: Vec<(T, T)> = vec![];
        for &(p, l) in cash {
            finite(p)?;
            finite(l)?;
            if h.val() == l.val() {
                if !h.same_value_and_risk(&l) {
                    return Ok(None);
                }
                same += p;
            } else if h.val() > l.val() {
                if let Some((v, old)) = later.last_mut()
                    && l.same_value_and_risk(old)
                {
                    *v += p
                } else {
                    later.push((p, l));
                }
            } else {
                return Ok(None);
            }
        }
        if later
            .iter()
            .any(|&(p, _)| p.val() < 0. || (p.val() == 0. && p.has_nonzero_derivative_lanes()))
        {
            return Ok(None);
        }
        later.retain(|&(p, _)| p.val() > 0.);
        let mut pieces = Vec::new();
        if let (Some(c), Some(p)) = (call, put) {
            if c.same_value_and_risk(&p) {
                if !call_base {
                    pieces.push(Piece {
                        net: finite(p * sale_pv - same)?,
                        put: true,
                        negate: false,
                        region: Region::Always,
                    });
                }
                return Ok(Some(Self {
                    pieces,
                    later,
                    sale_load: h,
                }));
            }
            if finite(c - p)?.val() <= 0. {
                return Err(E::InvalidTerms);
            }
        }
        let primal: Vec<_> = later.iter().map(|&(p, l)| (p.val(), l.val())).collect();
        // Even conditional on any preceding mesh point, every tilted-normal
        // mean lies inside this bound by at least 64 standard deviations.
        let bound = grid_extent
            + h.val()
                .abs()
                .max(later.iter().map(|&(_, l)| l.val().abs()).fold(0., f64::max))
            + 64.;
        let all = |yes| if yes { Region::Always } else { Region::Never };
        for (put, k) in [(true, put), (false, call)] {
            if let Some(strike) = k {
                // With call cash as the reference, the cap subtracts a put.
                let negate = !put && call_base;
                let put = put || call_base;
                let net = finite(strike * sale_pv - same)?;
                let region = if later.is_empty() {
                    if net.val() == 0. && net.has_nonzero_derivative_lanes() {
                        return Err(E::Numerical);
                    }
                    all(if put { net.val() > 0. } else { net.val() < 0. })
                } else if net.val() <= 0. {
                    all(!put)
                } else if later.len() == 1 {
                    Region::Single
                } else {
                    let f = |z| equation(&primal, h.val(), net.val(), z);
                    if finite(f(-bound))? <= 0. {
                        all(put)
                    } else if finite(f(bound))? >= 0. {
                        all(!put)
                    } else {
                        let root = brent_solve(f, -bound, bound, 4. * f64::EPSILON, 160)
                            .map_err(|_| E::Numerical)?;
                        let (mut weight, mut grad) = (0., 0.);
                        for &(p, l) in &primal {
                            let gap = h.val() - l;
                            let w = ((p.ln() - net.val().ln())
                                + gap * ((h.val() + l) * 0.5 - root))
                                .exp();
                            weight += w;
                            grad -= gap * w;
                        }
                        let slope = finite(grad / weight)?;
                        if slope == 0. {
                            return Err(E::Numerical);
                        }
                        let mut z = T::from_f64(root);
                        // Correct the implicit first and second jets without treating
                        // the exercise boundary as frozen in gamma/convexity.
                        for _ in 0..2 {
                            z = finite(z - equation(&later, h, net, z) / slope)?;
                        }
                        Region::Through(z)
                    }
                };
                pieces.push(Piece {
                    net,
                    put,
                    negate,
                    region,
                });
            }
        }
        Ok(Some(Self {
            pieces,
            later,
            sale_load: h,
        }))
    }
    pub(crate) fn expectation(&self, mean: T, sd: T) -> Result<T, E> {
        let log_factor = |l: T| l * (mean + l * ((sd - 1.) * (sd + 1.) * 0.5));
        let log_sale = log_factor(self.sale_load);
        let mut out = T::zero();
        for piece in &self.pieces {
            if sd.val() == 0. || matches!(piece.region, Region::Always) {
                let mut v = piece.net * log_sale.exp();
                for &(pv, l) in &self.later {
                    v -= pv * log_factor(l).exp();
                }
                if !matches!(piece.region, Region::Always) {
                    v = if piece.put {
                        T::zero().max_val(v)
                    } else {
                        T::zero().min_val(v)
                    };
                }
                out += finite(if piece.negate { -v } else { v })?;
                continue;
            }
            match piece.region {
                Region::Never | Region::Always => {}
                reg => {
                    // At a common crossing, split the redemption cash among the
                    // later bonds. Every exchange then exercises on the same side
                    // of the same Gaussian frontier (Jamshidian decomposition).
                    let call = !piece.put;
                    let mut option = T::zero();
                    for &(pv, l) in &self.later {
                        let f = finite(pv * log_factor(l).exp())?;
                        let gap = self.sale_load - l;
                        let std = finite(gap * sd)?;
                        if std.val() <= 0. || f.val() <= 0. {
                            return Err(E::Numerical);
                        }
                        let arg = if let Region::Through(z) = reg {
                            // log(allocated strike / forward). Retaining the
                            // difference avoids two rounded equal rates at tiny σ.
                            Some(gap * (mean - z + (self.sale_load + l) * sd * sd * 0.5))
                        } else {
                            None
                        };
                        let v = if let Some(a) = arg
                            && std.val() <= 1e-4
                            && a.val().abs() < 1e-4
                        {
                            let unit = ql_vol::OptionletModel::ShiftedLognormal { shift: T::one() }
                                .unit_price(T::zero(), a.exp_m1(), 1., std, call)
                                .map_err(|_| E::Numerical)?;
                            f * unit
                        } else {
                            let k = if let Some(a) = arg {
                                if a.val().abs() < 0.25 {
                                    f * a.exp()
                                } else {
                                    (f.ln() + a).exp()
                                }
                            } else {
                                piece.net * log_sale.exp()
                            };
                            ql_vol::black76_undiscounted(f, finite(k)?, std, T::one(), call)
                        };
                        if v.val() < 0. {
                            return Err(E::Numerical);
                        }
                        option += finite(v)?;
                    }
                    out += if call || piece.negate {
                        -option
                    } else {
                        option
                    };
                }
            }
        }
        finite(out)
    }
}
