//! Adjoint sweeps for tapes containing scaled or rational local derivatives.
use super::{
    ArenaTape, CONST_IDX, HashMap, JetCoeff, OpRecord, TapeJet2Node, TapeVar, WideVal, metadata,
};

type Nodes = HashMap<u64, TapeJet2Node>;
type Derivatives = (f64, Vec<f64>, Vec<Vec<f64>>);

#[derive(Clone, Copy)]
enum Weight<'a> {
    Scalar(f64),
    Jet(&'a JetCoeff),
}
impl Weight<'_> {
    fn mul(self, x: &WideVal) -> WideVal {
        match self {
            Self::Scalar(w) => x.mul_f64(w),
            Self::Jet(w) => w.mul(x),
        }
    }

    fn negative(self) -> Option<bool> {
        match self {
            Self::Scalar(w) => w.is_finite().then_some(w < 0.),
            Self::Jet(w) => {
                let (parts, special) = w.value.raw_parts();
                // Reserve exponent headroom for u32::MAX edges in each sweep.
                if special != 0.
                    || !w.value.is_dyadic()
                    || parts.iter().any(|&(_, e)| e.unsigned_abs() > 1 << 29)
                {
                    return None;
                }
                Some(parts.first().is_some_and(|p| p.0 < 0.))
            }
        }
    }
}

fn edges(
    op: &OpRecord<f64>,
    nodes: &Nodes,
    mut edge: impl FnMut(usize, Weight<'_>) -> Option<()>,
) -> Option<()> {
    if let Some(node) = op.jet_uid().and_then(|uid| nodes.get(&uid)) {
        for (&idx, grad) in node.inputs.iter().zip(&node.grad) {
            edge(idx as usize, Weight::Jet(grad))?;
        }
    } else {
        for (idx, w) in [(op.lhs, op.w_lhs), (op.rhs, op.w_rhs)] {
            if idx != CONST_IDX && w != 0. {
                edge(idx as usize, Weight::Scalar(w))?;
            }
        }
    }
    Some(())
}

// A single exact expansion (N=1) or outward-rounded endpoints (N=2).
// The interval pass accepts a requested component only if both endpoints
// round to identical bits. Special values and ambiguous results replay exactly.
#[derive(Clone)]
struct Value<const N: usize>([WideVal; N]);

impl<const N: usize> Default for Value<N> {
    fn default() -> Self {
        Self(std::array::from_fn(|_| WideVal::default()))
    }
}

impl<const N: usize> Value<N> {
    fn is_zero(&self) -> bool {
        self.0.iter().all(WideVal::is_zero)
    }
    fn rounded(&self) -> Option<f64> {
        let x = self.0[0].to_f64();
        (N == 1 || self.0[1].to_f64().to_bits() == x.to_bits()).then_some(x)
    }

    fn add_weighted(&mut self, seed: &Self, weight: Weight<'_>, keep: usize) -> Option<()> {
        if seed.is_zero() {
            return Some(());
        }
        let rev = if N == 1 {
            0
        } else {
            usize::from(weight.negative()?)
        };
        for i in 0..N {
            self.0[i].add_assign(&weight.mul(&seed.0[i ^ rev]));
            if N == 2 {
                self.0[i].round_outward(keep, i == 1);
            }
        }
        Some(())
    }

    fn negative(&self) -> Option<usize> {
        let mut sign = None;
        for x in &self.0 {
            if let Some(&(m, _)) = x.raw_parts().0.first() {
                let neg = usize::from(m < 0.);
                if sign.is_some_and(|s| s != neg) {
                    return None;
                }
                sign = Some(neg);
            }
        }
        Some(sign.unwrap_or(0))
    }

    fn add_product(&mut self, x: &Self, y: &Self, keep: usize) -> Option<()> {
        if x.is_zero() || y.is_zero() {
            return Some(());
        }
        // On sign-stable intervals the sign of the other factor decides
        // whether its two endpoints must be swapped. Replay a straddling
        // product at higher precision.
        let (sx, sy) = if N == 1 {
            (0, 0)
        } else {
            (x.negative()?, y.negative()?)
        };
        for i in 0..N {
            self.0[i].add_assign(&x.0[i ^ sy].mul_wide(&y.0[i ^ sx]));
            if N == 2 {
                self.0[i].round_outward(keep, i == 1);
            }
        }
        Some(())
    }
}

// Signed one-based indices identify copies of the same uncertain adjoint.
// Keep the most recent non-unit multiplier separately. Composing two
// multipliers in f64 could mistake a rounded product for an exact match.
#[derive(Clone, Copy, Default)]
struct CopyPath {
    direct: i64,
    scaled_from: i64,
    magnitude: f64,
}

impl CopyPath {
    fn through(self, weight: Weight<'_>) -> Self {
        let Weight::Scalar(w) = weight else {
            return Self::default();
        };
        let sign = if w < 0. { -1 } else { 1 };
        if w.abs() == 1. {
            Self {
                direct: sign * self.direct,
                scaled_from: sign * self.scaled_from,
                magnitude: self.magnitude,
            }
        } else {
            Self {
                direct: 0,
                scaled_from: sign * self.direct,
                magnitude: w.abs(),
            }
        }
    }

    fn cancels(self, other: Self) -> bool {
        (self.direct != 0 && self.direct == -other.direct)
            || (self.scaled_from != 0
                && self.scaled_from == -other.scaled_from
                && self.magnitude == other.magnitude)
    }
}

#[derive(Clone, Default)]
struct ReverseBar<const N: usize> {
    value: Value<N>,
    path: CopyPath,
}

fn reverse<const N: usize>(
    ops: &[OpRecord<f64>],
    nodes: &Nodes,
    seed: impl Fn(usize) -> f64,
    keep: usize,
    mut finish: impl FnMut(usize, Box<ReverseBar<N>>) -> Option<()>,
) -> Option<()> {
    // At most the current live dependency set needs expansion storage.
    let mut bars: Vec<Option<Box<ReverseBar<N>>>> = vec![None; ops.len()];
    for (k, op) in ops.iter().enumerate().rev() {
        let s = seed(k);
        let Some(mut bar) = bars.pop().unwrap().or_else(|| (s != 0.).then(Box::default)) else {
            continue;
        };
        if s != 0. {
            if N == 2 && !s.is_finite() {
                return None;
            }
            for a in &mut bar.value.0 {
                a.add_f64(s);
            }
            bar.path = CopyPath::default();
        }
        if N == 2 && bar.path.direct == 0 {
            bar.path.direct = k as i64 + 1;
        }
        // Opposite edges to the same parent carry the same uncertainty.
        let cancels = N == 2
            && op.lhs != CONST_IDX
            && op.lhs == op.rhs
            && op.w_lhs.is_finite()
            && op.w_lhs == -op.w_rhs;
        if !cancels && !bar.value.is_zero() {
            edges(op, nodes, |i, w| {
                let first = bars[i].is_none();
                let dest = bars[i].get_or_insert_with(Box::default);
                if N == 2 {
                    let path = bar.path.through(w);
                    if path.cancels(dest.path) {
                        bars[i] = None;
                        return Some(());
                    }
                    dest.path = if first { path } else { CopyPath::default() };
                }
                dest.value.add_weighted(&bar.value, w, keep)
            })?;
        }
        finish(k, bar)?;
    }
    Some(())
}

fn gradient<const N: usize>(
    ops: &[OpRecord<f64>],
    nodes: &Nodes,
    seeds: &[f64],
    keep: usize,
) -> Option<Vec<f64>> {
    let mut rounded = vec![0.; ops.len()];
    reverse::<N>(
        ops,
        nodes,
        |i| seeds[i],
        keep,
        |i, x| {
            rounded[i] = x.value.rounded()?;
            Some(())
        },
    )?;
    Some(rounded)
}

// Start with about 159 significant bits. Double the retained expansion
// on cancellation, then use an unrestricted sweep for ties or exceptional
// inputs. Short tapes seldom benefit from computing two endpoints.
fn certify<T>(
    len: usize,
    mut bounded: impl FnMut(usize) -> Option<T>,
    exact: impl FnOnce() -> Option<T>,
) -> T {
    if len >= 128
        && let Some(result) = [3, 6, 12, 24].into_iter().find_map(&mut bounded)
    {
        return result;
    }
    exact().expect("unrestricted adjoint sweep")
}

pub(in crate::tape) fn rounded_gradient(
    ops: &[OpRecord<f64>],
    nodes: &Nodes,
    seeds: &[f64],
) -> Vec<f64> {
    certify(
        ops.len(),
        |keep| gradient::<2>(ops, nodes, seeds, keep),
        || gradient::<1>(ops, nodes, seeds, 0),
    )
}

// Checkpoints must retain every low limb of the unpropagated prefix.
pub(in crate::tape) fn wide_propagate(
    ops: &[OpRecord<f64>],
    bar: &mut [WideVal],
    end: usize,
    start: usize,
    nodes: &Nodes,
    rounded: &mut [f64],
) {
    for k in (start..end).rev() {
        let seed = core::mem::take(&mut bar[k]);
        rounded[k] = seed.to_f64();
        if !seed.is_zero() {
            edges(&ops[k], nodes, |i, w| {
                bar[i].add_assign(&w.mul(&seed));
                Some(())
            })
            .expect("exact checkpoint sweep");
        }
    }
    for (dst, x) in rounded.iter_mut().zip(&bar[..start]) {
        *dst = x.to_f64();
    }
}

// Keep only ancestors of the selected output in the tangent work arrays.
// A zero first partial does not imply zero curvature, so trace both parents
// even when the reverse gradient would skip the edge.
struct OutputGraph {
    order: Vec<usize>,
    slot: Vec<u32>,
}

impl OutputGraph {
    fn new(ops: &[OpRecord<f64>], nodes: &Nodes) -> Self {
        let mut slot = vec![CONST_IDX; ops.len()];
        slot[ops.len() - 1] = 0;
        let mut order = Vec::new();
        for (k, op) in ops.iter().enumerate().rev() {
            if slot[k] == CONST_IDX {
                continue;
            }
            order.push(k);
            if let Some(node) = op.jet_uid().and_then(|uid| nodes.get(&uid)) {
                for &parent in &node.inputs {
                    slot[parent as usize] = 0;
                }
            } else {
                for parent in [op.lhs, op.rhs] {
                    if parent != CONST_IDX {
                        slot[parent as usize] = 0;
                    }
                }
            }
        }
        order.reverse();
        for (i, &k) in order.iter().enumerate() {
            slot[k] = i as u32;
        }
        Self { order, slot }
    }

    fn parent(&self, idx: u32) -> usize {
        self.slot[idx as usize] as usize
    }

    fn requested(&self, var: &TapeVar) -> Option<usize> {
        let i = *self.slot.get(var.idx as usize)?;
        (i != CONST_IDX).then_some(i as usize)
    }
}

impl ArenaTape<f64> {
    pub(super) fn wide_value_grad_and_hessian(
        &self,
        out: &TapeVar<f64>,
        vars: &[TapeVar<f64>],
        hessian_ops: &[[f64; 3]],
        nodes: &Nodes,
    ) -> Derivatives {
        let graph = OutputGraph::new(&self.ops[..=out.idx as usize], nodes);
        certify(
            graph.order.len(),
            |keep| self.tagged_derivatives::<2>(out, vars, hessian_ops, nodes, &graph, keep),
            || self.tagged_derivatives::<1>(out, vars, hessian_ops, nodes, &graph, 0),
        )
    }

    fn tagged_derivatives<const N: usize>(
        &self,
        out: &TapeVar<f64>,
        vars: &[TapeVar<f64>],
        hessian_ops: &[[f64; 3]],
        nodes: &Nodes,
        graph: &OutputGraph,
        keep: usize,
    ) -> Option<Derivatives> {
        let len = graph.order.len();
        let zero = Value::<N>::default();
        let mut adjoints = vec![None; len];
        reverse::<N>(
            &self.ops[..=out.idx as usize],
            nodes,
            |k| f64::from(k == out.idx as usize),
            keep,
            |k, val| {
                if !val.value.is_zero() {
                    adjoints[graph.slot[k] as usize] = Some(val);
                }
                Some(())
            },
        )?;
        let bar = |k: usize| adjoints[k].as_ref().map_or(&zero, |bar| &bar.value);
        let mut g = vec![0.; vars.len()];
        let mut h = vec![vec![0.; vars.len()]; vars.len()];
        let requested: Vec<_> = vars.iter().map(|v| graph.requested(v)).collect();
        let extent = requested.iter().flatten().max().map_or(0, |i| i + 1);
        let mut dot = Vec::with_capacity(len);
        let mut dbar = Vec::with_capacity(len);
        for (col, &idx) in requested.iter().enumerate() {
            let Some(col_idx) = idx else { continue };
            if let Some(previous) = requested[..col].iter().position(|&i| i == idx) {
                g[col] = g[previous];
                for row in &mut h {
                    row[col] = row[previous];
                }
                continue;
            }
            g[col] = bar(col_idx).rounded()?;
            dot.resize_with(len, Value::<N>::default);
            for v in &mut dot[col_idx].0 {
                v.add_f64(1.);
            }
            for (k, &original) in graph.order.iter().enumerate().skip(col_idx + 1) {
                let (previous, current) = dot.split_at_mut(k);
                edges(&self.ops[original], nodes, |i, w| {
                    current[0].add_weighted(&previous[graph.slot[i] as usize], w, keep)
                })?;
            }
            dbar.clear();
            dbar.resize_with(len, Value::<N>::default);
            for (k, &original) in graph.order.iter().enumerate().rev() {
                let op = &self.ops[original];
                dot.truncate(k);
                dbar.truncate((k + 1).max(extent));
                let b = bar(k);
                let (parents, current) = dbar.split_at_mut(k);
                let db = &current[0];
                if b.is_zero() && db.is_zero() {
                    continue;
                }
                if let Some(node) = op.jet_uid().and_then(|uid| nodes.get(&uid)) {
                    let width = node.inputs.len();
                    for (a, &idx) in node.inputs.iter().enumerate() {
                        let dest = &mut parents[graph.parent(idx)];
                        dest.add_weighted(db, Weight::Jet(&node.grad[a]), keep)?;
                        if b.is_zero() || b.0[0].raw_parts().1 != 0. {
                            continue;
                        }
                        let mut h_dot = Value::default();
                        for (j, &idx_b) in node.inputs.iter().enumerate() {
                            h_dot.add_weighted(
                                &dot[graph.parent(idx_b)],
                                Weight::Jet(&node.hess[a * width + j]),
                                keep,
                            )?;
                        }
                        dest.add_product(b, &h_dot, keep)?;
                    }
                    if b.0[0].raw_parts().1 != 0. {
                        special_rows(node, &b.0[0], &dot, parents, graph);
                    }
                } else {
                    let [ll, lr, rr] = hessian_ops[original];
                    for (idx, w, hl, hr) in [(op.lhs, op.w_lhs, ll, lr), (op.rhs, op.w_rhs, lr, rr)]
                    {
                        if idx == CONST_IDX {
                            continue;
                        }
                        let dest = &mut parents[graph.parent(idx)];
                        dest.add_weighted(db, Weight::Scalar(w), keep)?;
                        if !b.is_zero() {
                            let mut h_dot = Value::default();
                            for (i, c) in [(op.lhs, hl), (op.rhs, hr)] {
                                if i != CONST_IDX && c != 0. {
                                    h_dot.add_weighted(
                                        &dot[graph.parent(i)],
                                        Weight::Scalar(c),
                                        keep,
                                    )?;
                                }
                            }
                            dest.add_product(b, &h_dot, keep)?;
                        }
                    }
                }
            }
            for (row, &idx) in requested.iter().enumerate() {
                if let Some(i) = idx {
                    h[row][col] = dbar[i].rounded()?;
                }
            }
        }
        Some((out.val, g, h))
    }
}

// IEEE-special outgoing adjoints retain the original local term grouping.
fn special_rows<const N: usize>(
    node: &TapeJet2Node,
    seed: &WideVal,
    dot: &[Value<N>],
    dbar: &mut [Value<N>],
    graph: &OutputGraph,
) {
    let metadata = metadata();
    let mut entries = metadata
        .rows
        .chain(node.rows_head)
        .flat_map(|id| metadata.rows.get(id).iter())
        .take(node.rows_len);
    while let Some(row) = entries.next() {
        let mut h_dot = WideVal::default();
        let mut row_entries = entries.by_ref().take(row.row_len as usize);
        while let Some(entry) = row_entries.next() {
            let tangent = &dot[graph.parent(node.inputs[entry.index as usize])].0[0];
            if entry.row_len > 1 {
                // Symmetric rational halves or expansion limbs belong to
                // ONE coefficient, even if the tangent is infinite.
                let mut c = WideVal::default();
                c.add_rational_coeff(entry.coeff);
                for _ in 1..entry.row_len {
                    c.add_rational_coeff(
                        row_entries
                            .next()
                            .expect("missing Jet2 coefficient part")
                            .coeff,
                    );
                }
                if !tangent.is_zero() {
                    h_dot.add_assign(&tangent.mul_wide(&c));
                }
            } else if !tangent.is_zero() {
                h_dot.add_assign(&tangent.mul_rational_coeff(entry.coeff));
            }
        }
        dbar[graph.parent(node.inputs[row.index as usize])].0[0].add_assign(&seed.mul_wide(&h_dot));
    }
}

// The two arms have the same adjoint, even when its interval is wide.
// Omitting the correlation would require replaying the entire suffix.
#[test]
fn interval_gradient_certifies_rejoined_unit_edges() {
    let edge = |lhs, rhs, w_lhs, w_rhs| OpRecord {
        lhs,
        rhs,
        w_lhs,
        w_rhs,
    };
    let mut ops = vec![
        edge(CONST_IDX, CONST_IDX, 0., 0.),
        edge(0, CONST_IDX, 1., 0.),
        edge(0, 1, 1., -1.),
        edge(2, CONST_IDX, 1., 0.),
        edge(1, 3, 1., 1.),
    ];
    // Node 4 represents y + (x - y), with y = node 1.
    for i in 4..164 {
        ops.push(edge(i, CONST_IDX, 0.999_999_97, 0.));
    }
    let mut seeds = vec![0.; ops.len()];
    *seeds.last_mut().unwrap() = 1.;
    let nodes = Nodes::new();
    let bounded = gradient::<2>(&ops, &nodes, &seeds, 3).unwrap();
    assert_eq!(bounded[1], 0.);
    assert_eq!(bounded, gradient::<1>(&ops, &nodes, &seeds, 0).unwrap());

    // A weight other than ±1 or a separate seed breaks the shared path.
    for (weight, seed) in [(0.5, 0.), (1., 0.25), (-1., 0.)] {
        ops[3].w_lhs = weight;
        seeds[3] = seed;
        let actual = rounded_gradient(&ops, &nodes, &seeds);
        let exact = gradient::<1>(&ops, &nodes, &seeds, 0).unwrap();
        assert_ne!(exact[1], 0.);
        assert_eq!(actual, exact);
    }
}

#[test]
fn interval_gradient_certifies_rejoined_scaled_edges() {
    let op = |lhs, rhs, w_lhs, w_rhs| OpRecord {
        lhs,
        rhs,
        w_lhs,
        w_rhs,
    };
    let unary = |x, w| op(x, CONST_IDX, w, 0.);
    let nodes = Nodes::new();
    // Both sides carry the same uncertain seed in w*(x + y) - w*x.
    // Its origin may itself be the result of a non-unit scaling.
    let mut ops = vec![
        unary(CONST_IDX, 0.),
        unary(CONST_IDX, 0.),
        op(0, 1, 1., 1.),
        unary(2, 0.),
        unary(0, 0.),
        op(3, 4, 1., -1.),
    ];
    for k in 5..169 {
        ops.push(unary(k, 0.999_999_97));
    }
    let mut seeds = vec![0.; ops.len()];
    *seeds.last_mut().unwrap() = 1.;
    for w in [0.03125_f64, -0.040625, 1e-250, 1e250] {
        ops[3].w_lhs = w;
        ops[4].w_lhs = w;
        let bounded = gradient::<2>(&ops, &nodes, &seeds, 3).unwrap();
        assert_eq!(bounded[0], 0.);
        assert_eq!(bounded, gradient::<1>(&ops, &nodes, &seeds, 0).unwrap());
        // A one-tick difference or an independent seed is real exposure.
        for (rhs, seed) in [(w.next_up(), 0.), (w, 0.125)] {
            ops[4].w_lhs = rhs;
            seeds[4] = seed;
            let exact = gradient::<1>(&ops, &nodes, &seeds, 0).unwrap();
            assert_ne!(exact[0], 0.);
            assert_eq!(rounded_gradient(&ops, &nodes, &seeds), exact);
            seeds[4] = 0.;
        }
    }
}
