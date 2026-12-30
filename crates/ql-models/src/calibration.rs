use crate::{CosHestonEngine, HestonParams};
use nalgebra::{DMatrix, DVector};
use ql_ad::{Dual, Dual2, IftSystemSensitivity, Real};
use ql_math::{MathError, levenberg_marquardt};
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct HestonMarketQuote {
    pub strike: f64,
    pub expiry: f64,
    pub market_price: f64,
    pub is_call: bool,
}
#[derive(Clone, Debug)]
pub struct CalibratedHestonModel {
    pub params: HestonParams<f64>,
    pub rmse: f64,
    pub sensitivity: IftSystemSensitivity,
}
const POSITIVE_FLOOR: f64 = 1e-5;
const RHO_LIMIT: f64 = 0.995;

fn fit_parameters<T: Real>(
    x: &DVector<f64>,
    variable: impl Fn(f64, usize) -> T,
    reflect: bool,
) -> HestonParams<T> {
    let positive = |i| {
        let v = variable(x[i], i);
        if reflect && x[i] < POSITIVE_FLOOR {
            T::from_f64(2. * POSITIVE_FLOOR) - v
        } else {
            v.max_val(T::from_f64(POSITIVE_FLOOR))
        }
    };
    let rho = variable(x[4], 4);
    let rho = if reflect && x[4].abs() > RHO_LIMIT {
        // Triangle wave on the permitted interval. Each reflection
        // changes the derivative's sign and leaves its magnitude intact.
        let z = (x[4] + RHO_LIMIT).rem_euclid(4. * RHO_LIMIT) - 2. * RHO_LIMIT;
        T::from_f64(RHO_LIMIT - z.abs()) - (rho - x[4]) * z.signum()
    } else {
        rho.max_val(T::from_f64(-RHO_LIMIT))
            .min_val(T::from_f64(RHO_LIMIT))
    };
    HestonParams {
        v0: positive(0),
        kappa: positive(1),
        theta: positive(2),
        sigma_v: positive(3),
        rho,
    }
}

// Same-expiry single-strike COS prices share their frequencies and
// characteristic function. Keep each price's own phase and reduction order.
fn fit_residuals<T: Real>(
    p: HestonParams<T>,
    rate: f64,
    div: f64,
    unit: f64,
    quotes: &[HestonMarketQuote],
    mut set: impl FnMut(usize, T),
) {
    use crate::{
        ComplexUnitLogCharFunc,
        cos::{CosExpansion, CosMarket},
    };
    let engine = CosHestonEngine::default();
    let c = T::from_f64;
    let mut spectra = Vec::new();
    let mut i = 0;
    for batch in quotes.chunk_by(|a, b| a.expiry == b.expiry) {
        let t = c(batch[0].expiry);
        let window = engine.log_return_window(&p, T::zero(), T::zero(), t);
        spectra.clear();
        for q in batch {
            let market = CosMarket::new(c(100.), c(rate), c(div), t, q.is_call);
            let mut j = 0;
            let price = CosExpansion::new(&engine, market, window).single(
                c(q.strike / unit),
                |u| {
                    if j == spectra.len() {
                        spectra.push(p.char_func_unit_forward(u, t));
                    }
                    j += 1;
                    spectra[j - 1]
                },
                Some(&p),
            );
            set(i, price - q.market_price / unit);
            i += 1;
        }
    }
}

/// Fit all five parameters. A trial stopped by clipping is retried
/// with reflected steps over the same bounds. A clipped or singular
/// optimum has no identifiable unconstrained quote sensitivity and
/// returns `MathError::Singular`. Quote risks follow the input order.
pub fn calibrate_heston(
    spot: f64,
    rate: f64,
    div: f64,
    initial: HestonParams<f64>,
    quotes: &[HestonMarketQuote],
) -> Result<CalibratedHestonModel, MathError> {
    if !initial.is_valid()
        || ![spot, rate, div].iter().all(|x| x.is_finite())
        || spot <= 0.0
        || quotes.iter().any(|q| {
            !q.strike.is_finite()
                || q.strike <= 0.0
                || !q.expiry.is_finite()
                || q.expiry <= 0.0
                || !q.market_price.is_finite()
                || q.market_price < 0.0
        })
    {
        return Err(MathError::NonFiniteEvaluation);
    }
    if quotes.len() < 5 {
        return Err(MathError::Singular);
    }
    // Fit per 100 units of spot so the residual tolerance and LM damping are
    // independent of the currency scale. Quote risk below uses original units.
    let unit = spot / 100.;
    if unit == 0.
        || quotes.iter().any(|q| {
            !(q.strike / unit).is_finite()
                || !(q.market_price / unit).is_finite()
                || q.strike / unit == 0.
        })
    {
        return Err(MathError::NonFiniteEvaluation);
    }
    // Project before seeding AD. An initial value beyond the optimizer's
    // bounds otherwise has a zero Jacobian column and can never move.
    let x0 = DVector::from_vec(vec![
        initial.v0.max(POSITIVE_FLOOR),
        initial.kappa.max(POSITIVE_FLOOR),
        initial.theta.max(POSITIVE_FLOOR),
        initial.sigma_v.max(POSITIVE_FLOOR),
        initial.rho.clamp(-RHO_LIMIT, RHO_LIMIT),
    ]);
    let f = |x: &DVector<f64>, reflect: bool| {
        let mut d = DVector::zeros(quotes.len());
        let mut j = DMatrix::zeros(quotes.len(), 5);
        let p = fit_parameters(x, Dual::<5>::variable, reflect);
        fit_residuals(p, rate, div, unit, quotes, |i, v| {
            d[i] = v.val;
            for k in 0..5 {
                j[(i, k)] = v.d[k];
            }
        });
        (d, j)
    };
    const TOL: f64 = 1e-10;
    let mut sol = levenberg_marquardt(x0.clone(), |x| f(x, false), TOL, 100)?;
    if sol.as_slice()[..4].iter().any(|&v| v <= POSITIVE_FLOOR) || sol[4].abs() >= RHO_LIMIT {
        // A clipped trial can make a whole Jacobian column zero. Retry
        // with reflections, then test identifiability in physical units.
        let residual = |x: &DVector<f64>| {
            let mut d = DVector::zeros(quotes.len());
            fit_residuals(
                fit_parameters(x, |v, _| v, false),
                rate,
                div,
                unit,
                quotes,
                |i, v| d[i] = v,
            );
            d
        };
        let clipped = residual(&sol).norm();
        if clipped <= TOL {
            return Err(MathError::Singular);
        }
        let retry =
            levenberg_marquardt(x0, |x| f(x, true), TOL, 100).map_err(|_| MathError::Singular)?;
        let p = fit_parameters(&retry, |v, _| v, true);
        sol = DVector::from_row_slice(&[p.v0, p.kappa, p.theta, p.sigma_v, p.rho]);
        let fitted = residual(&sol);
        if !fitted.norm().is_finite() || fitted.norm() >= clipped {
            return Err(MathError::Singular);
        }
        for i in 0..5 {
            let mut bound = sol.clone();
            bound[i] = if i == 4 {
                RHO_LIMIT.copysign(sol[i])
            } else {
                POSITIVE_FLOOR
            };
            if (residual(&bound) - &fitted).norm() <= TOL {
                return Err(MathError::Singular);
            }
        }
    }
    let params = fit_parameters(&sol, |x, _| x, false);
    let mut r = DVector::zeros(quotes.len());
    let mut j = DMatrix::zeros(quotes.len(), 5);
    let mut h_opt = DMatrix::<f64>::zeros(5, 5);
    let model = fit_parameters(&sol, Dual2::<5>::variable, false);
    fit_residuals(model, rate, div, unit, quotes, |quote_index, p2| {
        r[quote_index] = p2.val;
        for i in 0..5 {
            j[(quote_index, i)] = p2.d1[i] / unit;
            for jcol in i..5 {
                let delta = p2.d1[i] * p2.d1[jcol] + p2.val * p2.d2[i][jcol];
                h_opt[(i, jcol)] += delta;
                if jcol != i {
                    h_opt[(jcol, i)] += delta;
                }
            }
        }
    });
    let rmse = r.norm() / (quotes.len() as f64).sqrt() * unit;
    if !rmse.is_finite() || !j.iter().all(|x| x.is_finite()) {
        return Err(MathError::NonFiniteEvaluation);
    }
    check_fit_hessian(&h_opt)?;
    let sens = IftSystemSensitivity::new(h_opt, -j.transpose());
    Ok(CalibratedHestonModel {
        params,
        rmse,
        sensitivity: sens,
    })
}

pub(crate) fn check_fit_hessian(h_opt: &DMatrix<f64>) -> Result<(), MathError> {
    if h_opt.iter().any(|x| !x.is_finite()) {
        return Err(MathError::NonFiniteEvaluation);
    }
    // Test the undamped Hessian in dimensionless units. An absolute
    // determinant cutoff would depend on the units used for prices.
    let scale = h_opt.diagonal().map(f64::sqrt);
    if scale.iter().any(|&x| !x.is_finite() || x == 0.) {
        return Err(MathError::Singular);
    }
    let normalized = h_opt.map_with_location(|i, j, x| x / scale[i] / scale[j]);
    if normalized.iter().any(|x| !x.is_finite()) {
        return Err(MathError::NonFiniteEvaluation);
    }
    let eigenvalues = nalgebra::SymmetricEigen::try_new(normalized, f64::EPSILON, 100)
        .ok_or(MathError::Singular)?
        .eigenvalues;
    if eigenvalues.min() <= h_opt.nrows() as f64 * f64::EPSILON * eigenvalues.max() {
        return Err(MathError::Singular);
    }
    Ok(())
}
