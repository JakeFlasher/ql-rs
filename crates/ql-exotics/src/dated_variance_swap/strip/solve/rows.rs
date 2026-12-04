//! Lower forward hedge: continuation only at first-date strike-barrier exits,
//! or a diagonal payoff. This avoids approximating a common log curvature
//! by thousands of artificial calendar options.
use super::*;
struct Path {
    v: Variable,
    i: usize,
    j: usize,
    weight: f64,
}
pub(super) fn trial(
    a: &DatedVariancePremiumStrip,
    b: &DatedVariancePremiumStrip,
    g: &[Q],
) -> Res<Trial> {
    let x = g.iter().map(display).collect::<Res<Vec<_>>>()?;
    if x.iter().any(|v| *v <= 0.) || x.windows(2).any(|p| p[0] >= p[1]) {
        return Err(Error::Numerical);
    }
    let da = domain(a, b);
    let db = domain(b, b);
    let first = g
        .iter()
        .position(|k| allowed(k, &da))
        .ok_or(Error::Resolution)?;
    let last = g
        .iter()
        .rposition(|k| allowed(k, &da))
        .ok_or(Error::Resolution)?;
    let early: Vec<_> = (first..=last)
        .filter(|&i| {
            i == first || i == last || a.points.binary_search_by(|p| p.0.cmp(&g[i])).is_ok()
        })
        .collect();
    let mut lp = Problem::new(OptimizationDirection::Minimize);
    let mut paths = Vec::new();
    let mut row_ids = Vec::new();
    for (i, &value) in x.iter().enumerate().take(last + 1).skip(first) {
        let w = value.max(1.);
        let v = lp.add_var(0., (0., f64::INFINITY));
        paths.push(Path {
            v,
            i,
            j: i,
            weight: w,
        });
    }
    for &i in &early {
        let begin = paths.len();
        for j in 0..g.len() {
            if i == j || !allowed(&g[j], &db) {
                continue;
            }
            let w = x[i].max(x[j]).max(1.);
            let cost = if (x[i] - x[j]).abs() < 0.5 * x[i] {
                -2. * ((x[j] - x[i]) / x[i]).ln_1p()
            } else {
                2. * (x[i].ln() - x[j].ln())
            };
            let v = lp.add_var(cost / w, (0., f64::INFINITY));
            paths.push(Path { v, i, j, weight: w });
        }
        let r = lp.add_constraint(
            paths[begin..]
                .iter()
                .map(|p| (p.v, (x[p.j] - x[p.i]) / p.weight)),
            ComparisonOp::Eq,
            0.,
        );
        row_ids.push((g[i].clone(), r));
    }
    let mass = lp.add_constraint(
        paths.iter().map(|p| (p.v, 1. / p.weight)),
        ComparisonOp::Eq,
        1.,
    );
    let mean = lp.add_constraint(
        paths.iter().map(|p| (p.v, x[p.i] / p.weight)),
        ComparisonOp::Eq,
        1.,
    );
    let mut claims = Vec::new();
    for (before, m) in [(true, a), (false, b)] {
        for (k, v) in m.interior() {
            let strike = display(k)?;
            let id = lp.add_constraint(
                paths.iter().filter_map(|p| {
                    let v = feature(strike, x[if before { p.i } else { p.j }]) / p.weight;
                    (v != 0.).then_some((p.v, v))
                }),
                ComparisonOp::Eq,
                display(&otm(k, v))?,
            );
            claims.push((before, k.clone(), id));
        }
    }
    let sol = super::lp_solve(&lp)?;
    let dual = |r| {
        sol.dual(r)
            .filter(|z| z.is_finite())
            .map(q)
            .ok_or(Error::Numerical)
    };
    let mut start = Portfolio {
        cash: dual(mass)?,
        stock: dual(mean)?,
        ..Default::default()
    };
    let mut end = Portfolio::default();
    for (before, k, id) in claims {
        static_term(if before { &mut start } else { &mut end }, &k, dual(id)?);
    }
    let barrier = row_ids
        .into_iter()
        .map(|(x, r)| Ok((x, dual(r)?)))
        .collect::<Res<BTreeMap<_, _>>>()?;
    let mut marginals = [vec![0.; g.len()], vec![0.; g.len()]];
    for p in paths {
        let w = sol.var_value(p.v) / p.weight;
        marginals[0][p.i] += w;
        marginals[1][p.j] += w;
    }
    let mut curves = Vec::new();
    for v in marginals {
        let (mut p, mut m) = (0., 0.);
        let mut puts = Vec::new();
        for (&f, w) in x.iter().zip(v) {
            let put = f.mul_add(p, -m);
            if !put.is_finite() {
                return Err(Error::Numerical);
            }
            puts.push(put);
            p += w;
            m = f.mul_add(w, m);
        }
        curves.push(puts);
    }
    Ok(Trial {
        hedge: StripHedge {
            start,
            end,
            calendar: BTreeMap::new(),
            barrier,
            sign: 1,
            clipped: None,
            jensen: false,
        },
        curves,
    })
}

pub(super) fn certify(
    h: &mut StripHedge,
    a: &DatedVariancePremiumStrip,
    b: &DatedVariancePremiumStrip,
    clip: Option<&(Q, Q)>,
    hi: &Q,
    logs: &LogBounds,
) -> Check {
    let da = domain(a, b);
    let db = domain(b, b);
    let mut worst = z();
    let mut cuts = Vec::new();
    let mut tail = false;
    // The diagonal continuation must cost at most zero on the whole common support.
    let slope = &h.start.stock + &h.end.stock;
    if da.1.is_none() && slope.is_positive() {
        h.start.short_call(a.highest(), &slope);
    }
    let local = da.0.is_positive() && da.1.is_some();
    let (mut ks, mut vs) = (Vec::new(), Vec::new());
    let smax = clip.map_or_else(|| -two() / hi, |(_, u)| -two() / u);
    for (x, hedge) in &mut h.barrier {
        if db.1.is_none() && &h.end.stock + &*hedge > smax {
            *hedge = &smax - &h.end.stock;
        }
        let mut row = h.end.clone();
        let phi_hi = -target_value(x, -1, clip, logs).unwrap();
        row.cash += h.start.at(x) + phi_hi - &*hedge * x;
        row.stock += &*hedge;
        let c = correct(&mut row, &BTreeMap::new(), 1, 1, b, &db, clip, hi, logs);
        if local {
            ks.push(x.clone());
            vs.push(h.start.at(x) - c.deduction);
        } else {
            worst = max(worst, c.deduction);
        }

        cuts.extend(c.cuts);
        tail |= c.tail;
    }
    // On compact first-date support the rows sit at its endpoints and at
    // traded early strikes. Lowering each node by its *own* shortfall is a
    // traded piecewise-linear repair, even if a node has zero market weight.
    if local {
        h.start = lines(&ks, &vs, None);
    }
    let mut knots: Vec<_> = h
        .start
        .puts
        .keys()
        .chain(h.end.puts.keys())
        .filter(|x| allowed(x, &da))
        .cloned()
        .chain([da.0.clone()])
        .collect();
    knots.extend(da.1.clone());
    for x in &knots {
        worst = max(worst, h.start.at(x) + h.end.at(x));
    }
    h.end.cash -= &worst;
    Check {
        deduction: worst,
        cuts,
        tail,
    }
}
