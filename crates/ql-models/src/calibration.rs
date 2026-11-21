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
pub fn calibrate_heston(
    spot: f64,
    rate: f64,
    div: f64,
    initial: HestonParams<f64>,
    quotes: &[HestonMarketQuote],
) -> Result<CalibratedHestonModel, MathError> {
    if ![
        spot,
        rate,
        div,
        initial.v0,
        initial.kappa,
        initial.theta,
        initial.sigma_v,
        initial.rho,
    ]
    .iter()
    .all(|x| x.is_finite())
        || spot <= 0.0
        || quotes.iter().any(|q| {
            !q.strike.is_finite()
                || q.strike <= 0.0
                || !q.expiry.is_finite()
                || q.expiry <= 0.0
                || !q.market_price.is_finite()
        })
    {
        return Err(MathError::NonFiniteEvaluation);
    }
    if quotes.len() < 5 {
        return Err(MathError::Singular);
    }
    let engine = CosHestonEngine::default();
    let x0 = DVector::from_vec(vec![
        initial.v0,
        initial.kappa,
        initial.theta,
        initial.sigma_v,
        initial.rho,
    ]);
    let f = |x: &DVector<f64>| {
        let mut d = DVector::zeros(quotes.len());
        let mut j = DMatrix::zeros(quotes.len(), 5);
        let vars = [
            Dual::<5>::variable(x[0], 0).max_val(Dual::from_value(1e-5)),
            Dual::variable(x[1], 1).max_val(Dual::from_value(1e-5)),
            Dual::variable(x[2], 2).max_val(Dual::from_value(1e-5)),
            Dual::variable(x[3], 3).max_val(Dual::from_value(1e-5)),
            Dual::variable(x[4], 4)
                .max_val(Dual::from_value(-0.995))
                .min_val(Dual::from_value(0.995)),
        ];
        let model = HestonParams {
            v0: vars[0],
            kappa: vars[1],
            theta: vars[2],
            sigma_v: vars[3],
            rho: vars[4],
        };
        let spot_d = Dual::from_value(spot);
        let rate_d = Dual::from_value(rate);
        let div_d = Dual::from_value(div);
        for (i, q) in quotes.iter().enumerate() {
            let p = engine.price(
                &model,
                spot_d,
                Dual::from_value(q.strike),
                rate_d,
                div_d,
                Dual::from_value(q.expiry),
                q.is_call,
            );
            d[i] = p.val - q.market_price;
            for k in 0..5 {
                j[(i, k)] = p.d[k];
            }
        }
        (d, j)
    };
    let sol = levenberg_marquardt(x0, f, 1e-10, 100)?;
    let params = HestonParams {
        v0: sol[0].max(1e-5),
        kappa: sol[1].max(1e-5),
        theta: sol[2].max(1e-5),
        sigma_v: sol[3].max(1e-5),
        rho: sol[4].clamp(-0.995, 0.995),
    };
    let mut r = DVector::zeros(quotes.len());
    let mut j = DMatrix::zeros(quotes.len(), 5);
    let mut h_opt = DMatrix::<f64>::zeros(5, 5);
    let vars = [
        Dual2::<5>::variable(sol[0], 0).max_val(Dual2::from_value(1e-5)),
        Dual2::<5>::variable(params.kappa, 1),
        Dual2::<5>::variable(params.theta, 2),
        Dual2::<5>::variable(params.sigma_v, 3),
        Dual2::<5>::variable(params.rho, 4),
    ];
    let model = HestonParams {
        v0: vars[0],
        kappa: vars[1],
        theta: vars[2],
        sigma_v: vars[3],
        rho: vars[4],
    };
    let spot_d = Dual2::from_value(spot);
    let rate_d = Dual2::from_value(rate);
    let div_d = Dual2::from_value(div);
    for (quote_index, q) in quotes.iter().enumerate() {
        let p2 = engine.price(
            &model,
            spot_d,
            Dual2::from_value(q.strike),
            rate_d,
            div_d,
            Dual2::from_value(q.expiry),
            q.is_call,
        );
        let residual = p2.val - q.market_price;
        r[quote_index] = residual;
        for i in 0..5 {
            j[(quote_index, i)] = p2.d1[i];
            for jcol in i..5 {
                let delta = p2.d1[i] * p2.d1[jcol] + residual * p2.d2[i][jcol];
                h_opt[(i, jcol)] += delta;
                if jcol != i {
                    h_opt[(jcol, i)] += delta;
                }
            }
        }
    }
    let rmse = (r.norm_squared() / quotes.len().max(1) as f64).sqrt();
    if h_opt.determinant().abs() < 1e-14 {
        for i in 0..5 {
            h_opt[(i, i)] += 1e-8;
        }
    }
    let sens = IftSystemSensitivity::new(h_opt, -j.transpose());
    Ok(CalibratedHestonModel {
        params,
        rmse,
        sensitivity: sens,
    })
}
