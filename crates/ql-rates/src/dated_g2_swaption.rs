//! Dated physical Bermudan exercise in a constant-parameter two-factor Gaussian model.
//! Values are propagated in units of the terminal discount bond, under its forward measure.
mod grid;
use crate::dated_hw_swaption::events::{ExerciseEvents, ResolvedExerciseSet};
use crate::g2::OuPair;
use crate::{DatedBermudanSwaption, DatedHwSwaptionError, G2PlusPlus, HwSwaptionGrid};
use grid::Plane;
use ql_curves::YieldTermStructure;
use ql_instruments::IndexMarket;
use ql_models::HullWhite1F;
use ql_time::DayCounter;
use thiserror::Error;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct G2SwaptionGrid {
    /// Points per factor, including endpoints. Values are flat outside the grid.
    pub x_points: usize,
    pub y_points: usize,
    /// Each axis spans this many marginal standard deviations on either side.
    pub std_devs: f64,
}
impl Default for G2SwaptionGrid {
    fn default() -> Self {
        Self {
            x_points: 101,
            y_points: 101,
            std_devs: 7.5,
        }
    }
}
#[derive(Debug, Error, PartialEq)]
pub enum DatedG2SwaptionError {
    #[error("invalid G2 mean reversion, volatility, or correlation")]
    InvalidModel,
    #[error("invalid G2 state grid")]
    InvalidGrid,
    #[error("unrepresentable conditional G2 swaption value")]
    InvalidValue,
    #[error(transparent)]
    Event(#[from] DatedHwSwaptionError),
}

impl DatedBermudanSwaption<f64> {
    /// The two centered unit-volatility OU states use the same fixed
    /// multiplicative deposit basis and whole-period delivery rules as the dated HW engine.
    pub fn price_g2<F: YieldTermStructure<f64> + ?Sized, D: YieldTermStructure<f64> + ?Sized>(
        &self,
        model: &G2PlusPlus<f64>,
        market: &IndexMarket<'_, F>,
        discount: &D,
        discount_clock: &DayCounter,
        model_clock: &DayCounter,
        grid: G2SwaptionGrid,
    ) -> Result<f64, DatedG2SwaptionError> {
        let &G2PlusPlus {
            a,
            sigma,
            b,
            eta,
            rho,
        } = model;
        if [a, b, sigma, eta].iter().any(|v| !v.is_finite() || *v < 0.)
            || !(-1.0..=1.).contains(&rho)
        {
            return Err(DatedG2SwaptionError::InvalidModel);
        }
        if grid.x_points < 3
            || grid.y_points < 3
            || !grid.std_devs.is_finite()
            || grid.std_devs <= 0.
            || std::alloc::Layout::array::<f64>(grid.x_points).is_err()
            || std::alloc::Layout::array::<f64>(grid.y_points).is_err()
        {
            return Err(DatedG2SwaptionError::InvalidGrid);
        }
        // For equal reversions only the factor sum loads bonds, even when |rho| < 1.
        let single = if eta == 0. {
            Some((a, sigma, grid.x_points))
        } else if sigma == 0. {
            Some((b, eta, grid.y_points))
        } else if a == b {
            Some((
                a,
                (sigma + rho * eta).hypot(eta * ((1. - rho) * (1. + rho)).sqrt()),
                grid.x_points,
            ))
        } else {
            None
        };
        if let Some((a, sigma, points)) = single {
            return Ok(self.price(
                &HullWhite1F { a, sigma },
                market,
                discount,
                discount_clock,
                model_clock,
                HwSwaptionGrid {
                    points,
                    std_devs: grid.std_devs,
                },
            )?);
        }
        let Some(set) = self.resolve_events(market, discount, discount_clock, model_clock)? else {
            return Ok(0.);
        };
        rollback(&set, model, grid)
    }
}
type V = [f64; 2];
// Coordinates are X and Y - rho X. Keep the small residual without
// subtracting almost equal variances or reconstructing Y on the grid.
fn unit_cov(m: &G2PlusPlus<f64>, t: f64) -> OuPair<f64> {
    OuPair::new(m.b, m.a, m.rho, t)
}
fn covariance(c: OuPair<f64>, u: V, v: V) -> f64 {
    let project = |x: V| [c.y * c.shift.mul_add(x[1], x[0]), c.x * x[1]];
    dot(project(u), project(v))
}
fn load(m: &G2PlusPlus<f64>, t: f64, end: f64, terminal: f64) -> V {
    let delay = end - t;
    let tau = terminal - end;
    let ax = (-m.a * delay).exp();
    let by = (-m.b * delay).exp();
    if ((m.b - m.a) * delay).abs() > 0.25 {
        let y = by * m.eta * G2PlusPlus::b_fn(m.b, tau);
        return [
            m.rho.mul_add(y, ax * m.sigma * G2PlusPlus::b_fn(m.a, tau)),
            y,
        ];
    }
    let (y, common) = OuPair::centered_loadings(m.b, m.a, m.eta, m.sigma, m.rho, tau);
    // exp(-b d) - exp(-a d) without losing the reversion gap.
    let gap = decay_gap(m, delay, ax, by);
    [gap.mul_add(m.rho * y, ax * common) * tau, by * y * tau]
}
fn decay_gap(m: &G2PlusPlus<f64>, dt: f64, ax: f64, by: f64) -> f64 {
    if m.a <= m.b {
        ax * ((m.a - m.b) * dt).exp_m1()
    } else {
        -by * ((m.b - m.a) * dt).exp_m1()
    }
}
fn dot(h: V, z: V) -> f64 {
    h[0].mul_add(z[0], h[1] * z[1])
}
struct Flow {
    scale: f64,
    load: V,
    amount: f64,
    growth: Option<(f64, f64, V)>,
}
fn flows(
    ex: &ExerciseEvents<f64>,
    set: &ResolvedExerciseSet<f64>,
    m: &G2PlusPlus<f64>,
) -> Vec<Flow> {
    let (t, h) = (ex.time, set.terminal_time);
    let c = unit_cov(m, t);
    ex.flows
        .iter()
        .map(|f| {
            let hp = load(m, t, f.payment, h);
            let growth = f.forecast.as_ref().map(|k| {
                let v = load(m, t, k.value, h);
                let e = load(m, t, k.end, h);
                let g = load(m, t, k.value, k.end);
                let pay_end = if f.payment <= k.end {
                    load(m, k.fixing, f.payment, k.end)
                } else {
                    load(m, k.fixing, k.end, f.payment).map(|u| -u)
                };
                let adj = covariance(
                    unit_cov(m, k.fixing - t),
                    load(m, k.fixing, k.value, k.end),
                    pay_end,
                );
                (
                    k.multiplier,
                    k.log_growth - 0.5 * covariance(c, g, [v[0] + e[0], v[1] + e[1]]) + adj,
                    g,
                )
            });
            Flow {
                scale: f.discount / set.terminal_df * (-0.5 * covariance(c, hp, hp)).exp(),
                load: hp,
                amount: f.amount,
                growth,
            }
        })
        .collect()
}
fn intrinsic(flows: &[Flow], z: V) -> Result<f64, DatedG2SwaptionError> {
    let v = flows.iter().fold(0., |sum, f| {
        let cash = f.growth.map_or(f.amount, |(mult, base, g)| {
            (base + dot(g, z)).exp_m1().mul_add(mult, f.amount)
        });
        (f.scale * dot(f.load, z).exp()).mul_add(cash, sum)
    });
    if v.is_finite() {
        Ok(v.max(0.))
    } else {
        Err(DatedG2SwaptionError::InvalidValue)
    }
}
fn rollback(
    set: &ResolvedExerciseSet<f64>,
    m: &G2PlusPlus<f64>,
    g: G2SwaptionGrid,
) -> Result<f64, DatedG2SwaptionError> {
    let mut planes = vec![Plane::origin()];
    for r in &set.rights {
        planes.push(Plane::at(r.time, *planes.last().unwrap(), m, g)?);
    }
    let mut next = Vec::new();
    for i in (0..planes.len()).rev() {
        let p = planes[i];
        let basis = i
            .checked_sub(1)
            .map(|j| flows(&set.rights[j], set, m))
            .unwrap_or_default();
        let mut values = if let Some(&end) = planes.get(i + 1) {
            p.continuation(end, &next, m)?
        } else {
            p.zeros()?
        };
        for (j, row) in values.chunks_exact_mut(p.v.n).enumerate() {
            let x = p.x.at(j);
            for (k, value) in row.iter_mut().enumerate() {
                *value = value.max(intrinsic(&basis, [x, p.shear.mul_add(x, p.v.at(k))])?);
            }
        }
        next = values;
    }
    let npv = next[0] * set.terminal_df;
    if npv.is_finite() {
        Ok(npv)
    } else {
        Err(DatedG2SwaptionError::InvalidValue)
    }
}
