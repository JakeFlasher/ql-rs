use super::{MarketModelError, TenorRestriction};
use ql_vol::AbcdFunction;

type Result<T> = std::result::Result<T, MarketModelError>;

#[derive(Clone, Debug)]
pub struct PeriodicSwaptionPrior {
    resets: Vec<f64>,
    restriction: TenorRestriction,
    shapes: Vec<AbcdFunction>,
    pillar_rms: Vec<f64>,
    targets: Vec<f64>,
    directions: Vec<Vec<f64>>,
    factors: usize,
}

impl PeriodicSwaptionPrior {
    /// Coarse swaption quotes are annualized at their own reset dates. The
    /// tenor clocks need not equal the financial accruals used for restriction.
    /// Each slab has an N×factors row-major matrix of signed directions.
    pub fn new(
        rate_times: &[f64],
        coarse_bonds: &[usize],
        coarse_accruals: &[f64],
        shapes: &[AbcdFunction],
        coarse_targets: &[f64],
        factors: usize,
        slab_directions: &[Vec<f64>],
    ) -> Result<Self> {
        let n = rate_times
            .len()
            .checked_sub(1)
            .ok_or(MarketModelError::Shape)?;
        let restriction = TenorRestriction::new(coarse_bonds, coarse_accruals)?;
        if n == 0
            || factors == 0
            || factors > n
            || shapes.len() != coarse_accruals.len()
            || coarse_targets.len() != shapes.len()
            || slab_directions.len() != n
            || slab_directions
                .iter()
                .any(|r| n.checked_mul(factors) != Some(r.len()))
        {
            return Err(MarketModelError::Shape);
        }
        if coarse_bonds.last() != Some(&n) {
            return Err(MarketModelError::Index);
        }
        if rate_times.iter().any(|&v| !v.is_finite() || v <= 0.)
            || rate_times.windows(2).any(|p| p[0] >= p[1])
            || coarse_targets.iter().any(|&a| !a.is_finite() || a < 0.)
        {
            return Err(MarketModelError::Domain);
        }
        let mut shapes = shapes.to_vec();
        let mut pillar_rms = Vec::with_capacity(shapes.len());
        for (f, &i) in shapes.iter_mut().zip(coarse_bonds) {
            AbcdFunction::validate(f.a, f.b, f.c, f.d).map_err(|_| MarketModelError::Domain)?;
            // Remove an exact power of two: only the relative ABCD shape is
            // needed. Squaring a tiny (or huge) quoted amplitude would lose it.
            let amp = f.a.abs().max(f.b.abs()).max(f.d);
            let pow =
                f64::from_bits(amp.to_bits() & f64::INFINITY.to_bits()).max(f64::MIN_POSITIVE);
            f.a /= pow;
            f.b /= pow;
            f.d /= pow;
            pillar_rms.push(shape_rms(f, rate_times[i])?);
        }
        let mut directions = slab_directions.to_vec();
        for (h, m) in directions.iter_mut().enumerate() {
            for (i, d) in m.chunks_exact_mut(factors).enumerate() {
                if d.iter().any(|v| !v.is_finite()) {
                    return Err(MarketModelError::Domain);
                }
                if i < h {
                    d.fill(0.);
                    continue;
                }
                let scale = d.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
                if scale > 0. {
                    let norm = d.iter().fold(0., |s, &v| f64::hypot(s, v / scale));
                    for v in d {
                        *v = (*v / scale) / norm;
                    }
                }
            }
        }
        Ok(Self {
            resets: rate_times[..n].to_vec(),
            restriction,
            shapes,
            pillar_rms,
            targets: coarse_targets.to_vec(),
            directions,
            factors,
        })
    }

    pub fn reset_times(&self) -> &[f64] {
        &self.resets
    }
    pub fn coarse_bonds(&self) -> &[usize] {
        self.restriction.bond_indices()
    }
    pub fn coarse_targets(&self) -> &[f64] {
        &self.targets
    }
    pub fn restriction(&self) -> &TenorRestriction {
        &self.restriction
    }
    pub fn factors(&self) -> usize {
        self.factors
    }

    /// Integrated fine co-terminal swap-rate roots. Scale a,b,d at each
    /// coarse pillar (not c), then interpolate coefficients linearly in reset
    /// time. Before/after the coarse pillars hold the nearest scaled shape.
    /// The last fine swap is its caplet: retain the last supplied ABCD time
    /// shape and set its RMS to the terminal fine caplet quote independently.
    pub fn roots(&self, scales: &[f64], last_caplet_vol: f64) -> Result<Vec<Vec<f64>>> {
        let n = self.resets.len();
        if scales.len() != self.shapes.len() {
            return Err(MarketModelError::Shape);
        }
        if scales.iter().any(|&v| !v.is_finite() || v <= 0.)
            || !last_caplet_vol.is_finite()
            || last_caplet_vol < 0.
        {
            return Err(MarketModelError::Domain);
        }
        let gains = scales
            .iter()
            .zip(&self.targets)
            .zip(&self.pillar_rms)
            .map(|((&s, &v), &r)| positive_ratio(v, s, r))
            .collect::<Result<Vec<_>>>()?;
        let pillars = &self.coarse_bonds()[..scales.len()];
        let mut out = self.directions.clone();
        for (i, &reset) in self.resets.iter().enumerate() {
            let (shape, gain) = if i + 1 == n {
                let f = self.shapes[pillars.len() - 1];
                (
                    f,
                    positive_ratio(last_caplet_vol, 1., shape_rms(&f, reset)?)?,
                )
            } else {
                let b = pillars.partition_point(|&j| j < i);
                if b == 0 || b == pillars.len() || pillars[b] == i {
                    let j = b.min(pillars.len() - 1);
                    (self.shapes[j], gains[j])
                } else {
                    let lo = self.resets[pillars[b - 1]];
                    let hi = self.resets[pillars[b]];
                    let left = (hi - reset) / (hi - lo);
                    let right = (reset - lo) / (hi - lo);
                    let (x, y) = (self.shapes[b - 1], self.shapes[b]);
                    let (p, q) = (left * gains[b - 1], right * gains[b]);
                    let amp = p.max(q);
                    if amp == 0. {
                        (x, 0.)
                    } else {
                        let blend = |a: f64, b: f64| (p / amp).mul_add(a, (q / amp) * b);
                        let f = AbcdFunction::new(
                            blend(x.a, y.a),
                            blend(x.b, y.b),
                            left.mul_add(x.c, right * y.c),
                            blend(x.d, y.d),
                        )
                        .map_err(|_| MarketModelError::Domain)?;
                        (f, amp)
                    }
                }
            };
            for (h, slab) in out[..=i].iter_mut().enumerate() {
                let row = &mut slab[i * self.factors..(i + 1) * self.factors];
                if gain == 0. {
                    row.fill(0.);
                    continue;
                }
                let lo = if h == 0 { 0. } else { self.resets[h - 1] };
                let hi = self.resets[h];
                let sd = match shape.variance(lo, hi, reset) {
                    Ok(var) if var < 0. => return Err(MarketModelError::Numerical),
                    Ok(var) if var.is_normal() => gain * var.sqrt(),
                    _ => {
                        // Integrated variance can underflow on a short slab
                        // while its annual RMS and scaled loading both survive.
                        let rms = shape
                            .volatility(lo, hi, reset)
                            .map_err(|_| MarketModelError::Numerical)?;
                        ql_ad::sum_products(&[(
                            ql_ad::ScaledJetCoeff::from_f64(gain),
                            [rms, (hi - lo).sqrt()],
                        )])
                    }
                };
                if !sd.is_finite() {
                    return Err(MarketModelError::Numerical);
                }
                if sd > 0. && row.iter().all(|&x| x == 0.) {
                    return Err(MarketModelError::Domain);
                }
                for x in row {
                    *x *= sd;
                }
            }
        }
        Ok(out)
    }
}

fn shape_rms(f: &AbcdFunction, t: f64) -> Result<f64> {
    let x = f
        .volatility(0., t, t)
        .map_err(|_| MarketModelError::Numerical)?;
    (x.is_finite() && x > 0.)
        .then_some(x)
        .ok_or(MarketModelError::Numerical)
}

fn positive_ratio(v: f64, scale: f64, rms: f64) -> Result<f64> {
    if v == 0. {
        return Ok(0.);
    }
    let x = ql_math::scaled_math::mul_ratio(scale, v, rms);
    (x > 0. && x.is_finite())
        .then_some(x)
        .ok_or(MarketModelError::Numerical)
}
