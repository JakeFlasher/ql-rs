mod rows;
mod spot;
use super::*;
use microlp::{ComparisonOp, Constraint, OptimizationDirection, Problem, SolveOptions, Variable};
use std::cmp::{max, min};

fn z() -> Q {
    Q::zero()
}
fn signq(s: i32) -> Q {
    Q::from_integer(s.into())
}
fn knots(early: Option<&DatedVariancePremiumStrip>, late: &DatedVariancePremiumStrip) -> Vec<Q> {
    let mut xs: Vec<_> = early
        .into_iter()
        .chain([late])
        .flat_map(|m| m.points.iter().map(|p| p.0.clone()))
        .filter(Q::is_positive)
        .chain([Q::one()])
        .collect();
    xs.sort();
    xs.dedup();
    xs
}
fn domain(m: &DatedVariancePremiumStrip, end: &DatedVariancePremiumStrip) -> (Q, Option<Q>) {
    let hi = match (&m.cap, &end.cap) {
        (Some(a), Some(b)) => Some(min(a, b).clone()),
        (s, t) => s.clone().or_else(|| t.clone()),
    };
    (max(m.floor.clone(), end.floor.clone()), hi)
}
fn allowed(x: &Q, d: &(Q, Option<Q>)) -> bool {
    *x >= d.0 && d.1.as_ref().is_none_or(|u| x <= u)
}
fn grid(xs: &[Q], end: &DatedVariancePremiumStrip, size: i64) -> Vec<Q> {
    let lo = if end.floor.is_zero() {
        pow2(&xs[0], -size)
    } else {
        end.floor.clone()
    };
    let hi = end
        .cap
        .clone()
        .unwrap_or_else(|| pow2(xs.last().unwrap(), size));
    let mut g: Vec<_> = xs
        .iter()
        .filter(|x| **x > lo && **x < hi)
        .cloned()
        .chain([lo.clone(), hi.clone()])
        .collect();
    g.sort();
    g.dedup();
    g
}
fn witness(
    early: Option<&DatedVariancePremiumStrip>,
    late: &DatedVariancePremiumStrip,
    g: &[Q],
    ss: Option<(&[f64], &Q)>,
    ts: Option<(&[f64], &Q)>,
) -> Option<StripWitness> {
    let end = late.witness(g, None, ts)?;
    let start = match early {
        Some(m) => Some(m.witness(g, Some(&end), ss)?),
        None => None,
    };
    Some(StripWitness { start, end })
}
fn baseline(
    early: Option<&DatedVariancePremiumStrip>,
    late: &DatedVariancePremiumStrip,
    xs: &[Q],
) -> Res<(Vec<Q>, StripWitness)> {
    if early.is_some_and(|e| !e.possible_before(late)) {
        return Err(Error::CalendarArbitrage);
    }
    for n in [2, 5, 12, 24, 52, 108, 224, 448, 896, 1023] {
        let g = grid(xs, late, n);
        if let Some(w) = witness(early, late, &g, None, None) {
            return Ok((g, w));
        }
        if late.floor.is_positive() && late.cap.is_some() {
            return Err(Error::CalendarArbitrage);
        }
    }
    Err(Error::Resolution)
}
fn signed_inner(w: &StripWitness, sign: i32, l: &LogBounds) -> Q {
    let (a, b) = w.end.log_values(l);
    let (c, d) = w
        .start
        .as_ref()
        .map_or_else(|| (z(), z()), |s| s.log_values(l));
    if sign == 1 { b - c } else { d - a }
}
fn static_term(h: &mut Portfolio, k: &Q, v: Q) {
    if *k >= Q::one() {
        h.cash -= &v * k;
        h.stock += &v;
    }
    h.put(k, v);
}
fn feature(k: f64, x: f64) -> f64 {
    if k >= 1. {
        (x - k).max(0.)
    } else {
        (k - x).max(0.)
    }
}
fn otm(k: &Q, p: &Q) -> Q {
    if k >= &Q::one() {
        p + Q::one() - k
    } else {
        p.clone()
    }
}
struct Rows {
    mass: Constraint,
    mean: Constraint,
    quotes: Vec<(Q, Constraint)>,
}
struct Trial {
    hedge: StripHedge,
    curves: Vec<Vec<f64>>,
}
fn lp_solve(lp: &Problem) -> Res<microlp::Solution> {
    let mut o = SolveOptions::default();
    o.tolerances.feasibility = 1e-10;
    o.tolerances.prune_epsilon = 1e-12;
    lp.solve_with(o)
        .map_err(|_| Error::Resolution)?
        .into_solution()
        .map_err(|_| Error::Resolution)
}
fn trial(markets: &[&DatedVariancePremiumStrip], grid: &[Q], sign: i32) -> Res<Trial> {
    let end = *markets.last().unwrap();
    if markets.len() == 2 && sign == 1 {
        return rows::trial(markets[0], end, grid);
    }
    let n = grid.len();
    let x = grid.iter().map(display).collect::<Res<Vec<_>>>()?;
    if x.iter().any(|&v| v <= 0.) || x.windows(2).any(|p| p[0] >= p[1]) {
        return Err(Error::Numerical);
    }
    let mut lp = Problem::new(OptimizationDirection::Minimize);
    let mut vars = Vec::<Vec<Variable>>::new();
    let mut rows = Vec::new();
    let sc: Vec<f64> = x.iter().map(|&v| v.max(1.)).collect(); // variable = mass × max(1,X)
    for (j, m) in markets.iter().enumerate() {
        let d = domain(m, end);
        let sense = if j + 1 == markets.len() { sign } else { -sign };
        let vv: Vec<_> = grid
            .iter()
            .enumerate()
            .map(|(i, k)| {
                let terminal_atom = !(markets.len() == 2 && sign < 0 && j == 1)
                    || i == 0
                    || i + 1 == n
                    || end.points.binary_search_by(|p| p.0.cmp(k)).is_ok();
                let hi = if terminal_atom && allowed(k, &d) {
                    f64::INFINITY
                } else {
                    0.
                };
                lp.add_var((-2. * x[i].ln()) * f64::from(sense) / sc[i], (0., hi))
            })
            .collect();
        let mass = lp.add_constraint((0..n).map(|i| (vv[i], 1. / sc[i])), ComparisonOp::Eq, 1.);
        let mean = lp.add_constraint((0..n).map(|i| (vv[i], x[i] / sc[i])), ComparisonOp::Eq, 1.);
        let mut qr = Vec::new();
        for (k, p) in m.interior() {
            let strike = display(k)?;
            let price = display(&otm(k, p))?;
            let row = lp.add_constraint(
                (0..n).filter_map(|i| {
                    let v = feature(strike, x[i]) / sc[i];
                    (v != 0.).then_some((vv[i], v))
                }),
                ComparisonOp::Eq,
                price,
            );
            qr.push((k.clone(), row));
        }
        rows.push(Rows {
            mass,
            mean,
            quotes: qr,
        });
        vars.push(vv);
    }
    let mut cal = Vec::new();
    if markets.len() == 2 {
        for j in 1..n.saturating_sub(1) {
            if sign < 0 && end.points.binary_search_by(|p| p.0.cmp(&grid[j])).is_err() {
                continue;
            }
            let strike = x[j];
            let row = lp.add_constraint(
                (0..n)
                    .flat_map(|i| {
                        let v = feature(strike, x[i]) / sc[i];
                        [(vars[0][i], v), (vars[1][i], -v)]
                    })
                    .filter(|&(_, v)| v != 0.),
                ComparisonOp::Le,
                0.,
            );
            cal.push((grid[j].clone(), row));
        }
    }
    let sol = lp_solve(&lp)?;
    let dual = |r| {
        sol.dual(r)
            .filter(|x| x.is_finite())
            .map(q)
            .ok_or(Error::Numerical)
    };
    let mut statics = Vec::new();
    for r in rows {
        let mut h = Portfolio {
            cash: dual(r.mass)?,
            stock: dual(r.mean)?,
            ..Default::default()
        };
        for (k, i) in r.quotes {
            static_term(&mut h, &k, dual(i)?);
        }
        statics.push(h);
    }
    let mut end = statics.pop().unwrap();
    let mut start = statics.pop().unwrap_or_default();
    let mut calendar = BTreeMap::new();
    for (k, i) in cal {
        let v = max(z(), -dual(i)?);
        if v.is_zero() {
            continue;
        }
        if k >= Q::one() {
            start.cash += &v * &k;
            start.stock -= &v;
            end.cash -= &v * &k;
            end.stock += &v;
        }
        calendar.insert(k, v);
    }
    let mut curves = Vec::new();
    for v in vars {
        let mut prob = 0.;
        let mut sum = 0.;
        let mut ps = Vec::new();
        for i in 0..n {
            let p = sol.var_value(v[i]) / sc[i];
            let put = x[i].mul_add(prob, -sum);
            if !put.is_finite() || !p.is_finite() {
                return Err(Error::Numerical);
            }
            ps.push(put);
            prob += p;
            sum = p.mul_add(x[i], sum);
        }
        curves.push(ps);
    }
    Ok(Trial {
        hedge: StripHedge {
            start,
            end,
            calendar,
            sign,
            clipped: None,
            barrier: BTreeMap::new(),
            jensen: false,
        },
        curves,
    })
}

fn target_value(x: &Q, sign: i32, clip: Option<&(Q, Q)>, logs: &LogBounds) -> Option<Q> {
    let center = clip.map_or(x, |(a, b)| {
        if x < a {
            a
        } else if x > b {
            b
        } else {
            x
        }
    });
    if center.is_zero() {
        return None;
    }
    let (a, b) = logs.value(center);
    let v = if sign > 0 { a } else { -b };
    Some(v - Q::from_integer((2 * sign).into()) * (x - center) / center)
}
struct Check {
    deduction: Q,
    cuts: Vec<(Q, Q)>,
    tail: bool,
}
// Minimize target minus this linear hedge on EVERY support interval, not
// just at solver nodes. For the convex log the unique interior contact is
// the log tangent x=-2/slope; for the negative log check endpoints.
#[allow(clippy::too_many_arguments)]
fn correct(
    port: &mut Portfolio,
    cal: &BTreeMap<Q, Q>,
    calendar_sign: i32,
    side: i32,
    m: &DatedVariancePremiumStrip,
    dom: &(Q, Option<Q>),
    clip: Option<&(Q, Q)>,
    last: &Q,
    logs: &LogBounds,
) -> Check {
    if dom.1.is_none() {
        let slope = match clip {
            Some((_, v)) => -Q::from_integer((2 * side).into()) / v,
            None if side > 0 => -two() / last,
            _ => z(),
        };
        if port.stock > slope {
            let drop = &port.stock - slope;
            port.short_call(m.highest(), &drop);
        }
    }
    let mut h = port.clone();
    for (k, v) in cal {
        h.put(k, v * signq(calendar_sign));
    }
    let mut ks = vec![dom.0.clone()];
    ks.extend(h.puts.keys().filter(|x| allowed(x, dom)).cloned());
    if let Some((a, b)) = clip {
        ks.extend([a, b].into_iter().filter(|x| allowed(x, dom)).cloned());
    }
    if let Some(u) = &dom.1 {
        ks.push(u.clone());
    }
    ks.sort();
    ks.dedup();
    let mut check = Check {
        deduction: z(),
        cuts: Vec::new(),
        tail: false,
    };
    let mut visit = |x: Q, extra: bool| {
        if let Some(cost) = target_value(&x, side, clip, logs) {
            let err = h.at(&x) - cost;
            if err.is_positive() {
                if x.is_zero() || x > *last {
                    check.tail = true;
                }
                check.deduction = max(check.deduction.clone(), err.clone());
                if extra {
                    check.cuts.push((err, x));
                }
            }
        }
    };
    for (i, k) in ks.iter().enumerate() {
        visit(k.clone(), false);
        if side > 0 && (i + 1 < ks.len() || dom.1.is_none()) {
            let slope = h.slope(k);
            if slope.is_negative() {
                let x = -two() / slope;
                if x > *k
                    && ks.get(i + 1).is_none_or(|u| &x < u)
                    && clip.is_none_or(|(a, b)| &x >= a && &x <= b)
                {
                    visit(x, true);
                }
            }
        }
    }
    port.cash -= &check.deduction;
    check
}
fn portfolio_chord(end: &DatedVariancePremiumStrip, logs: &LogBounds) -> Portfolio {
    let vals: Vec<_> = end.points.iter().map(|(k, _)| logs.value(k).1).collect();
    polygon(end, &vals)
}
fn polygon(end: &DatedVariancePremiumStrip, vals: &[Q]) -> Portfolio {
    polygon_tail(end, vals, None)
}
fn polygon_tail(end: &DatedVariancePremiumStrip, vals: &[Q], tail: Option<Q>) -> Portfolio {
    let ks: Vec<_> = end.points.iter().map(|p| p.0.clone()).collect();
    lines(&ks, vals, tail.or_else(|| end.cap.is_none().then(z)))
}
fn lines(ks: &[Q], ys: &[Q], tail: Option<Q>) -> Portfolio {
    let slopes: Vec<_> = (1..ks.len())
        .map(|i| (&ys[i] - &ys[i - 1]) / (&ks[i] - &ks[i - 1]))
        .collect();
    let mut last = tail.unwrap_or_else(|| slopes.last().cloned().unwrap_or_default());
    let mut h = Portfolio {
        cash: ys.last().unwrap() - &last * ks.last().unwrap(),
        stock: last.clone(),
        ..Default::default()
    };
    for (i, next) in slopes.iter().enumerate().rev() {
        h.put(&ks[i + 1], &last - next);
        last = next.clone();
    }
    h
}
// If every adjacent pair of quoted strike nodes has at least one zero
// atom in the maximal law, no alternative can assign mass between them:
// interval rounding would give positive mass to both enclosing nodes.
fn identified(
    m: &DatedVariancePremiumStrip,
    l: &LogBounds,
) -> Option<(StripLaw, Portfolio, Portfolio)> {
    let hi = m.cap.as_ref()?;
    if m.floor.is_zero() {
        return None;
    }
    let law = m.chord_law(&m.floor, hi)?;
    let mut previous = false;
    let mut ys = Vec::new();
    let atoms: BTreeMap<_, _> = law.atoms.iter().map(|(k, _)| (k, l.value(k).0)).collect();
    for (k, _) in &m.points {
        let here = atoms.get(k);
        if previous && here.is_some() {
            return None;
        }
        previous = here.is_some();
        // On each interval the line is below a tangent at the occupied
        // endpoint (or below every tangent when both endpoints are empty).
        ys.push(here.cloned().unwrap_or_else(|| {
            atoms
                .iter()
                .map(|(a, v)| v - two() * (k - *a) / *a)
                .min()
                .unwrap()
        }));
    }
    Some((law, polygon(m, &ys), portfolio_chord(m, l)))
}
fn negate(mut p: Portfolio) -> Portfolio {
    p.cash = -p.cash;
    p.stock = -p.stock;
    for v in p.puts.values_mut() {
        *v = -&*v;
    }
    p
}
fn identified_pair(
    early: Option<&DatedVariancePremiumStrip>,
    late: &DatedVariancePremiumStrip,
    l: &LogBounds,
) -> Option<Res<LogVarianceRange>> {
    let (b, low, high) = identified(late, l)?;
    let (a, sl, sh) = if let Some(e) = early {
        let (a, lo, hi) = identified(e, l)?;
        (Some(a), lo, hi)
    } else {
        (None, Portfolio::default(), Portfolio::default())
    };
    let w = StripWitness { start: a, end: b };
    let sub = StripHedge {
        start: negate(sh),
        end: low,
        calendar: BTreeMap::new(),
        barrier: BTreeMap::new(),
        jensen: false,
        clipped: None,
        sign: 1,
    };
    let sup = StripHedge {
        start: sl,
        end: negate(high),
        calendar: BTreeMap::new(),
        barrier: BTreeMap::new(),
        jensen: false,
        clipped: None,
        sign: -1,
    };
    let cost = |h: &StripHedge| h.end.cost(late) + early.map_or_else(z, |m| h.start.cost(m));
    Some((|| {
        Ok(LogVarianceRange {
            minimum: signed_extreme(
                1,
                cost(&sub),
                signed_inner(&w, 1, l),
                StripAttainment::Attained,
                w.clone(),
                Some(sub),
            )?,
            maximum: signed_extreme(
                -1,
                cost(&sup),
                signed_inner(&w, -1, l),
                StripAttainment::Attained,
                w,
                Some(sup),
            )?,
        })
    })())
}
fn jensen_hedge(forward: bool) -> StripHedge {
    let mut h = StripHedge {
        start: Portfolio::default(),
        end: Portfolio::default(),
        calendar: BTreeMap::new(),
        barrier: BTreeMap::new(),
        sign: 1,
        clipped: None,
        jensen: forward,
    };
    if !forward {
        h.end.cash = two();
        h.end.stock = -two();
    }
    h
}
fn signed_extreme(
    sign: i32,
    l: Q,
    h: Q,
    att: StripAttainment,
    w: StripWitness,
    hedge: Option<StripHedge>,
) -> Res<LogVarianceExtreme> {
    let (b, i) = if sign == 1 { (l, h) } else { (-l, -h) };
    Ok(LogVarianceExtreme {
        outer: rounded(&b, sign < 0)?,
        inner: rounded(&i, sign > 0)?,
        attainment: att,
        witness: w,
        hedge,
        bound: Some(b),
        witness_bound: i,
    })
}
fn simple_upper(
    end: &DatedVariancePremiumStrip,
    init: &StripWitness,
    logs: &LogBounds,
    tol: &Q,
) -> Res<LogVarianceExtreme> {
    if end.floor.is_zero() {
        let lb = init.end.log_values(logs).0;
        return Ok(LogVarianceExtreme {
            outer: f64::INFINITY,
            inner: rounded(&lb, false)?,
            bound: None,
            witness_bound: lb,
            attainment: StripAttainment::Unbounded,
            witness: init.clone(),
            hedge: None,
        });
    }
    let h = portfolio_chord(end, logs);
    let ub = h.cost(end);
    let hedge = StripHedge {
        start: Portfolio::default(),
        end: h,
        calendar: BTreeMap::new(),
        sign: 1,
        clipped: None,
        barrier: BTreeMap::new(),
        jensen: false,
    };
    // This one-date portfolio is already a superhedge, not a subhedge to the negated payoff.
    let mut last = end.highest().clone().max(Q::one()) * two();
    for _ in 0..15 {
        let e = end.cap.clone().unwrap_or_else(|| last.clone());
        let law = end.chord_law(&end.floor, &e);
        if let Some(law) = law {
            let val = law.log_values(logs).0;
            if &ub - &val <= *tol {
                let attainment = if end.cap.is_some() {
                    StripAttainment::Attained
                } else {
                    StripAttainment::OnlyLimit
                };
                return Ok(LogVarianceExtreme {
                    outer: rounded(&ub, true)?,
                    inner: rounded(&val, false)?,
                    bound: Some(ub),
                    witness_bound: val,
                    witness: StripWitness {
                        start: None,
                        end: law,
                    },
                    attainment,
                    hedge: Some(hedge),
                });
            }
        }
        if end.cap.is_some() {
            break;
        }
        last = &last * &last;
    }
    Err(Error::Resolution)
}
#[allow(clippy::too_many_arguments)]
fn oracle(
    early: Option<&DatedVariancePremiumStrip>,
    late: &DatedVariancePremiumStrip,
    sign: i32,
    g0: &[Q],
    init: &StripWitness,
    logs: &LogBounds,
    tol: &Q,
    cfg: VarianceStripAccuracy,
) -> Res<LogVarianceExtreme> {
    let mut g = g0.to_vec();
    let markets: Vec<_> = early.into_iter().chain([late]).collect();
    let mut chosen = init.clone();
    let mut inner = signed_inner(init, sign, logs);
    let mut cert: Option<(Q, StripHedge)> = None;
    for _ in 0..cfg.max_refinements {
        if g.len() > cfg.max_nodes {
            return Err(Error::Resolution);
        }
        let Trial { mut hedge, curves } = trial(&markets, &g, sign)?;
        for eps in [0., 1e-15, 1e-13, 1e-11, 1e-9, 1e-7] {
            let lift = q(eps);
            let s = early.map(|_| (curves[0].as_slice(), &lift));
            if let Some(v) = witness(early, late, &g, s, Some((curves.last().unwrap(), &lift))) {
                let mut candidates = vec![v.clone()];
                for b in [false, true] {
                    if sign < 0 {
                        if let (Some(e), Some(p)) = (early, &v.start) {
                            candidates.push(StripWitness {
                                start: Some(p.collapsed(e, b)),
                                end: v.end.clone(),
                            });
                        }
                    } else {
                        let end = v.end.collapsed(late, b);
                        if v.start.as_ref().is_none_or(|a| end.dominates(a)) {
                            candidates.push(StripWitness {
                                start: v.start.clone(),
                                end,
                            });
                        }
                    }
                }
                for v in candidates {
                    let target = signed_inner(&v, sign, logs);
                    if target < inner {
                        inner = target;
                        chosen = v;
                    }
                }
                break;
            }
        }
        let hi = g.last().unwrap().clone();
        let lo = g[0].clone();
        let clip = early
            .filter(|_| late.cap.is_none() || late.floor.is_zero())
            .map(|_| (lo.clone(), hi.clone()));
        let mut cuts = Vec::new();
        let mut tail = false;
        if sign == 1
            && let Some(m) = early
        {
            let c = rows::certify(&mut hedge, m, late, clip.as_ref(), &hi, logs);
            cuts.extend(c.cuts);
            tail |= c.tail;
        } else {
            if let Some(m) = early {
                let ck = correct(
                    &mut hedge.start,
                    &hedge.calendar,
                    -1,
                    -sign,
                    m,
                    &domain(m, late),
                    clip.as_ref(),
                    &hi,
                    logs,
                );
                cuts.extend(ck.cuts);
                tail |= ck.tail;
            }
            let ck = correct(
                &mut hedge.end,
                &hedge.calendar,
                1,
                sign,
                late,
                &domain(late, late),
                clip.as_ref(),
                &hi,
                logs,
            );
            cuts.extend(ck.cuts);
            tail |= ck.tail;
        }
        // Outside a right tangent at U, 0 <= phi−phi_c <= 2(X−U)^+/U.
        // On the lower-forward problem the common convex residual is free by Jensen.
        if sign < 0 && late.cap.is_none() && clip.is_some() {
            let k = late.highest();
            hedge.end.short_call(k, &(two() / &hi));
        }
        hedge.clipped = clip;
        let mut bound = hedge.end.cost(late) + early.map_or_else(z, |m| hedge.start.cost(m));
        if sign > 0 && bound.is_negative() {
            hedge = jensen_hedge(early.is_some());
            bound = z();
        }
        if cert.as_ref().is_none_or(|p| bound > p.0) {
            cert = Some((bound, hedge));
        }
        let (outer, _) = cert.as_ref().unwrap();
        if outer > &inner {
            return Err(Error::Numerical);
        }
        if &inner - outer <= *tol {
            let a = if early.is_none() || late.floor.is_positive() && late.cap.is_some() {
                StripAttainment::Attained
            } else if sign < 0 {
                StripAttainment::OnlyLimit
            } else {
                StripAttainment::NotEstablished
            };
            let (l, h) = cert.unwrap();
            return signed_extreme(sign, l, inner, a, chosen, Some(h));
        }
        let mut extra = Vec::new();
        cuts.sort_by(|a, b| b.0.cmp(&a.0));
        for (err, x) in cuts {
            if err > tol / Q::from_integer(16.into()) && x > lo && x < hi {
                extra.push(x);
            }
        }
        if extra.is_empty() || tail {
            if late.floor.is_zero() {
                extra.push(&lo / Q::from_integer(16.into()));
            }
            if late.cap.is_none() {
                extra.push(&hi * Q::from_integer(16.into()));
            }
        }
        if extra.is_empty() {
            for k in g.windows(2) {
                extra.push((&k[0] + &k[1]) / two());
            }
        }
        let old = g.len();
        // Keep every original strike exactly. Two auxiliary contacts that
        // are indistinguishable to the floating optimizer add no new column.
        for point in extra {
            if let Err(i) = g.binary_search(&point) {
                let f = display(&point)?;
                let close = |v: &Q| {
                    display(v)
                        .is_ok_and(|x| (x - f).abs() <= 32. * f64::EPSILON * f.abs().max(x.abs()))
                };
                if !g.get(i).is_some_and(close) && !(i > 0 && close(&g[i - 1])) {
                    g.insert(i, point);
                }
            }
        }
        if g.len() == old {
            return Err(Error::Resolution);
        }
    }
    Err(Error::Resolution)
}
pub(super) fn bounds(
    early: Option<&DatedVariancePremiumStrip>,
    late: &DatedVariancePremiumStrip,
    tol: Q,
    cfg: VarianceStripAccuracy,
) -> Res<LogVarianceRange> {
    if !tol.is_positive() || cfg.max_nodes < 2 || cfg.max_refinements == 0 {
        return Err(Error::Input);
    }
    if early.is_some_and(|p| {
        p.basis.index != late.basis.index
            || p.basis.as_of != late.basis.as_of
            || p.basis.fixing >= late.basis.fixing
    }) {
        return Err(Error::Window);
    }
    let mut range = solve(early, late, tol, cfg)?;
    for endpoint in [&mut range.minimum, &mut range.maximum] {
        if let Some(h) = &mut endpoint.hedge {
            h.start.basis = early.map(HedgeBasis::new);
            h.end.basis = Some(HedgeBasis::new(late));
        }
    }
    Ok(range)
}

fn solve(
    early: Option<&DatedVariancePremiumStrip>,
    late: &DatedVariancePremiumStrip,
    tol: Q,
    cfg: VarianceStripAccuracy,
) -> Res<LogVarianceRange> {
    let xs = knots(early, late);
    if xs.len() > cfg.max_nodes {
        return Err(Error::Resolution);
    }
    let (g, init) = baseline(early, late, &xs)?;
    let logs = LogBounds::new(&tol);
    if let Some(r) = identified_pair(early, late, &logs) {
        return r;
    }
    let same = if let Some(e) = early {
        e.common(late, &g).map(|p| StripWitness {
            start: Some(p.clone()),
            end: p,
        })
    } else {
        let law = StripLaw {
            atoms: vec![(Q::one(), Q::one())],
        };
        late.points
            .iter()
            .all(|(k, p)| law.p(k) == *p)
            .then_some(StripWitness {
                start: None,
                end: law,
            })
    };
    let minimum = if let Some(w) = same {
        let h = jensen_hedge(early.is_some());
        signed_extreme(1, z(), z(), StripAttainment::Attained, w, Some(h))?
    } else if early.is_none()
        && let Some(r) = spot::lower(late, &logs, &tol, cfg)
    {
        r
    } else {
        oracle(early, late, 1, &g, &init, &logs, &tol, cfg)?
    };
    // A terminal maximal law and independently minimizing earlier law can
    // be used together only after checking convex order of the actual witnesses.
    if let Some(e) = early
        && late.floor.is_positive()
    {
        let tighter = &tol / Q::from_integer(3.into());
        let g = knots(None, e);
        let (grid, base) = baseline(None, e, &g)?;
        let el = if let Some(r) = identified_pair(None, e, &logs) {
            r.map(|p| p.minimum)
        } else if let Some(r) = spot::lower(e, &logs, &tighter, cfg) {
            Ok(r)
        } else {
            oracle(None, e, 1, &grid, &base, &logs, &tighter, cfg)
        };
        if let (Ok(el), Ok(mut upper)) = (el, simple_upper(late, &init, &logs, &tighter))
            && upper.witness.end.dominates(&el.witness.end)
        {
            let mut h = upper.hedge.take().unwrap();
            h.start = negate(el.hedge.unwrap().end);
            let bound = upper.bound.unwrap() - el.bound.unwrap();
            let value = upper.witness_bound - el.witness_bound;
            upper.witness.start = Some(el.witness.end);
            return Ok(LogVarianceRange {
                minimum,
                maximum: LogVarianceExtreme {
                    outer: rounded(&bound, true)?,
                    inner: rounded(&value, false)?,
                    bound: Some(bound),
                    witness_bound: value,
                    witness: upper.witness,
                    hedge: Some(h),
                    attainment: if late.cap.is_some() {
                        StripAttainment::Attained
                    } else {
                        StripAttainment::OnlyLimit
                    },
                },
            });
        }
    }
    let maximum = if early.is_none() {
        simple_upper(late, &init, &logs, &tol)?
    } else if late.floor.is_zero() {
        let i = -signed_inner(&init, -1, &logs);
        LogVarianceExtreme {
            outer: f64::INFINITY,
            inner: rounded(&i, false)?,
            bound: None,
            witness_bound: i,
            attainment: StripAttainment::Unbounded,
            witness: init,
            hedge: None,
        }
    } else {
        oracle(early, late, -1, &g, &init, &logs, &tol, cfg)?
    };
    Ok(LogVarianceRange { minimum, maximum })
}
