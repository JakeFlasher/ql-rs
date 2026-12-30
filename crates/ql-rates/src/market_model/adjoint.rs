//! Reverse derivative of one entire coupon book with innovations held fixed.
use super::{
    ForwardCoupon, ForwardDynamics, ForwardStep, MarketCouponBook, MarketModelDriver,
    MarketModelError, MarketModelPath, SwapRateStep, finite,
};
use ql_ad::{Real, TapeScope, TapeVar};

type Result<T> = std::result::Result<T, MarketModelError>;
type V = TapeVar<f64>;

#[derive(Debug, Clone)]
pub struct StepAdjoint {
    /// Partial derivatives in the *supplied* N×factors loading basis.
    pub factor_root: Vec<f64>,
    pub displacements: Option<Vec<f64>>,
}

#[derive(Debug, Clone)]
pub struct MarketPathAdjoint {
    pub price: f64,
    pub coupon_pvs: Vec<f64>,
    /// Derivatives of the sum of all coupon values.
    pub forwards: Vec<f64>,
    /// Absent if the first tenor bond matures at time zero: P(0,0) is identically 1.
    pub initial_discount: Option<f64>,
    pub steps: Vec<StepAdjoint>,
}

fn inputs(x: &[f64]) -> Vec<V> {
    TapeScope::with_active(|t| x.iter().map(|&v| t.input(v)).collect())
}

impl MarketCouponBook<f64> {
    /// Record the chosen evolution once and reverse the total portfolio PV.
    /// Coupon terms, tenor, measure schedule and standard normals are
    /// fixed. Bumping a calibrated *market quote* additionally requires the
    /// derivative of the supplied parameters/loadings with respect to that quote.
    pub fn path_adjoint(
        &self,
        initial: &MarketModelPath<'_, f64>,
        driver: MarketModelDriver<'_, f64>,
        normals: &[Vec<f64>],
    ) -> Result<MarketPathAdjoint> {
        use MarketModelDriver as D;
        if initial.time() != 0.
            || initial.rate_times() != driver.grid().tenor()
            || initial.accruals() != driver.accruals()
        {
            return Err(MarketModelError::Shape);
        }
        let _scope = TapeScope::guard();
        let grid = driver.grid();
        let forwards = inputs(initial.forwards());
        let d0 = initial.cashflow_pv(0, 1.)?;
        let discount = if grid.tenor()[0] == 0. {
            V::one()
        } else {
            TapeScope::with_active(|t| t.input(d0))
        };
        let path = MarketModelPath::new(grid.tenor(), driver.accruals(), &forwards, discount)?;
        let book = MarketCouponBook::new(
            self.coupons
                .iter()
                .map(|c| ForwardCoupon {
                    fixing: c.fixing,
                    payment: c.payment,
                    face: V::from_f64(c.face),
                    accrual: c.accrual,
                    strike: V::from_f64(c.strike),
                    kind: c.kind,
                })
                .collect(),
        )?;
        // Outside a coupon's horizon an input's adjoint is naturally zero.
        let mut slabs = Vec::new();
        let values = match driver {
            D::Forward(m, _) | D::Balland(m) | D::Terminal(m, _) => {
                let mut steps = Vec::with_capacity(m.steps().len());
                for s in m.steps() {
                    let root = inputs(s.factor_root());
                    let shifts = match s.dynamics() {
                        ForwardDynamics::Normal => None,
                        ForwardDynamics::DisplacedLognormal(d) => Some(inputs(d)),
                    };
                    let law = shifts
                        .clone()
                        .map_or(ForwardDynamics::Normal, ForwardDynamics::DisplacedLognormal);
                    steps.push(ForwardStep::new(
                        s.accruals(),
                        law,
                        s.factors(),
                        &root,
                        s.first_alive(),
                        s.numeraire(),
                    )?);
                    slabs.push((root, shifts));
                }
                let evo = grid.clone().bind(steps)?;
                let law = match driver {
                    D::Forward(_, s) => D::Forward(&evo, s),
                    D::Terminal(_, s) => D::Terminal(&evo, s),
                    D::Balland(_) => D::Balland(&evo),
                    _ => unreachable!(),
                };
                book.path_values(&path, law, normals)?
            }
            D::SwapRate(m, scheme) => {
                let mut steps = Vec::with_capacity(m.steps().len());
                for s in m.steps() {
                    let (root, shifts) = (inputs(s.factor_root()), inputs(s.displacements()));
                    steps.push(SwapRateStep::constant_maturity(
                        s.accruals(),
                        &shifts,
                        s.factors(),
                        &root,
                        s.first_alive(),
                        s.numeraire(),
                        s.span(),
                    )?);
                    slabs.push((root, Some(shifts)));
                }
                let evo = grid.clone().bind_swap_rates(steps)?;
                book.path_values(&path, D::SwapRate(&evo, scheme), normals)?
            }
        };
        let mut signs = 0;
        let mut cash = 0.;
        let mut peak = 0.0_f64;
        for (&v, c) in values.iter().zip(&self.coupons) {
            cash += v.val();
            peak = peak.max(v.val().abs());
            if c.face != 0. && v.has_nonzero_derivative_lanes() {
                let floor = c.kind == super::ForwardCouponKind::Floorlet;
                signs |= if (c.face < 0.) ^ floor { 1 } else { 2 };
            }
        }
        let reverse = |sum: V| {
            sum.has_nonzero_derivative_lanes()
                .then(|| TapeScope::gradient_from(sum))
        };
        let wide = || {
            let one = ql_ad::ScaledJetCoeff::from_f64(1.);
            let terms: Vec<_> = values.iter().map(|&x| (one, [x])).collect();
            let total = ql_ad::sum_products(&terms);
            (total.val(), reverse(total))
        };
        let (price, adjoints) =
            if signs == 3 || !cash.is_finite() || (peak > 0. && cash.abs() <= 1e-8 * peak) {
                wide()
            } else {
                let adjoints = reverse(values.iter().copied().fold(V::zero(), |sum, x| sum + x));
                // Even same-sign coupons can offset through discounting. Retry if
                // the net fixing risk is tiny beside a live contractual loading.
                let cancelled = adjoints.as_ref().is_some_and(|a| {
                    self.coupons.iter().zip(&values).any(|(c, v)| {
                        (c.kind == super::ForwardCouponKind::Forward || v.val() != 0.)
                            && super::curve::cancelled(
                                a.gradient(forwards[c.fixing]),
                                c.face.abs() * c.accrual,
                            )
                    })
                });
                if cancelled { wide() } else { (cash, adjoints) }
            };
        let price = finite(price)?;
        let grad = |x: V| finite(adjoints.as_ref().map_or(0., |a| a.gradient(x)));
        let collect = |vars: Vec<V>| vars.into_iter().map(grad).collect::<Result<Vec<_>>>();
        let steps = slabs
            .into_iter()
            .map(|(root, shifts)| {
                Ok(StepAdjoint {
                    factor_root: collect(root)?,
                    displacements: shifts.map(collect).transpose()?,
                })
            })
            .collect::<Result<_>>()?;
        Ok(MarketPathAdjoint {
            price,
            coupon_pvs: values.iter().map(|v| v.val()).collect(),
            forwards: collect(forwards)?,
            initial_discount: (grid.tenor()[0] > 0.).then(|| grad(discount)).transpose()?,
            steps,
        })
    }
}
