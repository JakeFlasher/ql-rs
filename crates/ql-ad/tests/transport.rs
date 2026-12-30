use ql_ad::{TransportError, try_transport_bounds};

fn close(a: f64, b: f64) {
    assert!((a - b).abs() < 2e-11, "{a} vs {b}");
}

#[test]
fn forward_straddle_matches_beiglbock_henry_labordere_penkner() {
    // Section 4.2, eq. (32). Two-point Gauss integration is exact for
    // the conditional cost (1-x²)/2. The paper's hedge remains feasible.
    let a = 1. / 3_f64.sqrt();
    let x = [-a, a];
    let mut y = vec![];
    let mut q = vec![];
    for s in x {
        y.extend([-(3. + s) / 2., s, (3. - s) / 2.]);
        q.extend([(1. - s) / 12., 1. / 3., (1. + s) / 12.]);
    }
    let costs: Vec<Vec<_>> = x
        .iter()
        .map(|s| y.iter().map(|r| (r - s).abs()).collect())
        .collect();
    let b = try_transport_bounds(&[0.5; 2], &q, &costs, Some((&x, &y))).unwrap();
    close(b.lower.value, 1. / 3.);
    assert!(b.upper.value > b.lower.value + 0.01);
    for (opt, sign) in [(&b.lower, 1.), (&b.upper, -1.)] {
        let mut val = 0.;
        let mut mass = vec![0.; y.len()];
        for (i, &s) in x.iter().enumerate() {
            let mut moment = 0.;
            for (j, &r) in y.iter().enumerate() {
                let w = opt.coupling[i][j];
                assert!(w >= 0.);
                mass[j] += w;
                moment += w * (r - s);
                val += w * costs[i][j];
                let hedge =
                    opt.source_potentials[i] + opt.target_potentials[j] + opt.delta[i] * (r - s);
                assert!(sign * (costs[i][j] - hedge) >= -1e-12);
                if w > 1e-10 {
                    close(hedge, costs[i][j]);
                }
            }
            close(moment, 0.);
            close(opt.coupling[i].iter().sum(), 0.5);
        }
        for (&p, &target) in mass.iter().zip(&q) {
            close(p, target);
        }
        close(val, opt.value);
    }
}

const CONTACT_X: [f64; 5] = [-0.75, -0.25, 0., 0.25, 0.75];
const CONTACT_Y: [f64; 5] = [-1., -0.5, 0., 0.5, 1.];

fn contact_target<T: ql_ad::Real>(e: T) -> [T; 5] {
    let c = T::from_f64;
    let tail = c(3. / 32.) + e;
    [tail, c(2. / 32.), c(22. / 32.) - e - e, c(2. / 32.), tail]
}

// The martingale trade has zero mean. Moving e from the centre
// to each endpoint increases E|Y| by exactly 2e.
fn crossing(x: f64, y: f64) -> f64 {
    let delta = if x == 0. { 0. } else { x.signum() };
    y.abs() - x.abs() - delta * (y - x)
}

#[test]
fn near_contact_preserves_the_small_cost_of_crossing() {
    for (power, cash, permute) in [
        (36, 0., false),
        (40, 1., false),
        (40, 0., true),
        (52, 0., false),
    ] {
        let x = if permute {
            [-0.25, 0.25, -0.75, 0.75, 0.]
        } else {
            CONTACT_X
        };
        let y = if permute {
            [1., 0.5, 0., -0.5, -1.]
        } else {
            CONTACT_Y
        };
        let p = x.map(|s| if s == 0. { 0.5 } else { 0.125 });
        let e = 2_f64.powi(-power);
        let q = contact_target(e);
        let cost: Vec<Vec<_>> = x
            .iter()
            .map(|&s| y.iter().map(|&r| cash + crossing(s, r)).collect())
            .collect();
        let b = try_transport_bounds(&p, &q, &cost, Some((&x, &y))).unwrap();
        assert_eq!(
            (b.lower.value, b.upper.value),
            (cash + 2. * e, cash + 2. * e)
        );
    }
}

#[test]
fn a_small_call_spread_has_a_sign_even_on_identical_supports() {
    // The last state absorbs, leaving the same three-state market at
    // both ordinary and very small total probability.
    let grid = [0., 1., 2., 3.];
    let cost = grid.map(|x| grid.map(|y| crossing(x - 1., y - 1.)).to_vec());
    for a in [0.25, 2_f64.powi(-40)] {
        let target = |d: f64| [a + d, 2. * a - 2. * d, a + d, 1. - 4. * a];
        let p = target(0.);
        let e = a * f64::EPSILON;
        let bounds = |q: &[f64]| try_transport_bounds(&p, q, &cost, Some((&grid, &grid)));
        let entropy = |q: &[f64]| ql_ad::try_entropy_martingale(&p, q, &grid, &grid, 100);
        assert_eq!(bounds(&target(-e)), Err(TransportError::Infeasible));
        assert_eq!(entropy(&target(-e)), Err(TransportError::Infeasible));
        let b = bounds(&target(e)).unwrap();
        assert_eq!((b.lower.value, b.upper.value), (2. * e, 2. * e));
        let row = &entropy(&target(e)).unwrap().coupling[1];
        close(row[0] / e, 1.);
        close(row[2] / e, 1.);
    }
}

#[test]
fn contact_uses_signed_prices_and_active_strikes_in_the_same_units() {
    use ql_ad::MartingaleContact;
    let x = [-3., -2., -1.5, 1.];
    let p = [0.125, 0.75, 0., 0.125];
    let q = [0.3125, 0.5, 0., 0.1875];
    let contact =
        |p: &[f64], q: &[f64], j, scale| MartingaleContact::at_strike((&x, p), (&x, q), j, scale);
    let gap = contact(&p, &q, 1, 4.).unwrap();
    assert_eq!(gap.delta(-2.), 0.75);
    assert_eq!(gap.payoff(-2., -3.), 0.1875);
    assert_eq!(gap.payoff(-2., 1.), 0.1875);
    assert_eq!(gap.price(), 0.046875);
    assert_eq!(contact(&q, &p, 1, 4.).unwrap().price(), -gap.price());
    assert_eq!(contact(&p, &p, 1, 4.).unwrap().price(), 0.);
    for bad in [
        contact(&p, &q, 1, 0.),
        contact(&p, &q, 1, f64::INFINITY),
        contact(&p, &q, 2, 1.),
        contact(&p, &q, 4, 1.),
        contact(&[], &q, 1, 1.),
        contact(&p, &q[..3], 1, 1.),
        contact(&[0.; 4], &q, 1, 1.),
        contact(&p, &[0., 1., -1., 1.], 1, 1.),
        MartingaleContact::at_strike((&[f64::NAN], &[1.]), (&x, &q), 1, 1.),
    ] {
        assert!(matches!(bad, Err(TransportError::InvalidInput(_))));
    }
}

#[test]
fn opposite_support_extremes_keep_the_contact_width_and_scaled_payoff() {
    let contact = ql_ad::MartingaleContact::at_strike(
        (&[-1e308], &[1.]),
        (&[-1.6e308, -1e308, 1.4e308], &[0.4, 0.5, 0.1]),
        1,
        1e308,
    )
    .unwrap();
    close(contact.delta(-1e308), 0.8);
    close(contact.price(), 0.24);
    close(contact.payoff(-1e308, -1.6e308), 0.48);
    close(contact.payoff(-1e308, 1.4e308), 0.48);
    close(contact.payoff(-1.6e308, 1.4e308), 2.4);
    assert_eq!(contact.payoff(1e308, 1.4e308), 0.);
}

#[test]
fn absorbing_contact_excludes_one_sided_moves_in_a_small_component() {
    // At 2, the call prices agree. X=2 has to stay at 2, so the two
    // extra tail atoms can only be supplied by the middle row.
    let grid = [0., 1., 2., 3.];
    let payoff = [vec![0.; 4], vec![1., 0., 1., 2.], vec![0.; 4], vec![0.; 4]];
    for a in [2_f64.powi(-7), 2_f64.powi(-27), 2_f64.powi(-52)] {
        let e = a * f64::EPSILON;
        let p = [a, 2. * a, a, 1. - 4. * a];
        let q = [a + e, 2. * (a - e), a + e, p[3]];
        let b = try_transport_bounds(&p, &q, &payoff, Some((&grid, &grid))).unwrap();
        for opt in [b.lower, b.upper] {
            assert_eq!(opt.value, 2. * e);
            assert_eq!(opt.coupling[1], [e, q[1], e, 0.]);
            assert_eq!(opt.coupling[2], [0., 0., a, 0.]);
        }
    }
}

#[test]
fn entropy_converges_on_the_conditional_mean_of_a_rare_row() {
    use ql_ad::{Dual2, try_entropy_martingale};
    let c = Dual2::<1>::from_value;
    let x = Dual2::variable(0.1, 0);
    for mass in [1e-160, 1e-200, 1e-300] {
        let tilt = (x - 0.5) * mass;
        let law = try_entropy_martingale(
            &[c(mass), c(1. - mass)],
            &[c(0.5) - tilt, c(0.5) + tilt],
            &[x, c(0.5)],
            &[c(0.), c(1.)],
            80,
        )
        .unwrap();
        // A binary target has the unique conditional up probability x.
        let up = law.coupling[0][1] / mass;
        close(up.val, x.val);
        close(up.d1[0], 1.);
        close(up.d2[0][0], 0.);
    }
}

#[test]
fn entropy_resolves_crossing_price_and_sensitivity_near_contact() {
    use ql_ad::{Dual, try_entropy_martingale};
    let c = Dual::<1>::from_value;
    let x = CONTACT_X.map(c);
    let y = CONTACT_Y.map(c);
    let p = CONTACT_X.map(|s| c(if s == 0. { 0.5 } else { 0.125 }));
    for e in [0., 2_f64.powi(-36), 2_f64.powi(-40), 2_f64.powi(-52)] {
        // At exact contact a perturbation opening the cut changes the active face.
        let gap = if e == 0. { c(0.) } else { Dual::variable(e, 0) };
        let q = contact_target(gap);
        let law = try_entropy_martingale(&p, &q, &x, &y, 100).unwrap();
        let mut price = c(0.);
        for (row, s) in law.coupling.iter().zip(CONTACT_X) {
            for (&mass, r) in row.iter().zip(CONTACT_Y) {
                price += mass * crossing(s, r);
            }
        }
        if e == 0. {
            assert_eq!(price.val, 0.);
        } else {
            assert!((price.val / (2. * e) - 1.).abs() < 1e-8, "{e}: {price:?}");
            assert!((price.d[0] - 2.).abs() < 2e-8, "{e}: {price:?}");
        }
    }
}

#[test]
fn entropy_crossing_curvature_with_a_split_target() {
    use ql_ad::{Dual2, try_entropy_martingale};
    let c = Dual2::<2>::from_value;
    let e = Dual2::variable(2_f64.powi(-52), 0) + Dual2::variable(0., 1);
    // Split the central target, listing the smaller atom first.
    let small = c(2_f64.powi(-36));
    let q = [c(0.375) + e, small, c(0.25) + e, c(0.375) - small - e * 2.];
    let x = [0.25, 1.5].map(c);
    let y = [0., 1., 2., 1.].map(c);
    let law = try_entropy_martingale(&[c(0.5); 2], &q, &x, &y, 100).unwrap();
    // With b = e - a, stationarity after merging the two central columns gives
    // a(3/8+a)(1/4-2b)² = b(1/4+b)(1/8-2a)², so a = e/7 + 512e²/343 + O(e³).
    let a = law.coupling[0][2];
    close(a.val / e.val, 1. / 7.);
    close(a.d1[0], 1. / 7.);
    close(a.d2[0][0], 1024. / 343.);
    close(a.d2[0][1], 1024. / 343.);
}

#[test]
fn adjacent_contacts_resolve_different_small_call_spreads() {
    let e = f64::EPSILON;
    let x = [0.5, 1.5, 2.5];
    let y = [0., 1., 2., 3.];
    let p = [0.25, 0.5, 0.25];
    let q = [0.125 + e, 0.375 + 2. * e, 0.375 - 7. * e, 0.125 + 4. * e];
    let law = ql_ad::try_entropy_martingale(&p, &q, &x, &y, 100).unwrap();
    for (strike, gap) in [(1., e), (2., 4. * e)] {
        let cost: Vec<Vec<_>> = x
            .iter()
            .map(|&s| {
                y.iter()
                    .map(|&t| crossing(s - strike, t - strike) / 2.)
                    .collect()
            })
            .collect();
        let bounds = try_transport_bounds(&p, &q, &cost, Some((&x, &y))).unwrap();
        let price = law
            .coupling
            .iter()
            .flatten()
            .zip(cost.iter().flatten())
            .map(|(w, c)| w * c)
            .sum::<f64>();
        for value in [bounds.lower.value, bounds.upper.value, price] {
            close(value / gap, 1.);
        }
    }
}

#[test]
fn entropy_separates_nearly_coincident_strikes() {
    let d = 2_f64.powi(-40);
    let grid = [0., 1., 1. + d, 2., 3.];
    let p = [0.125, 0.25, 0.25, 0.25, 0.125];
    let mut q = p;
    // Spread each interior row onto its neighbours, preserving its mean.
    for i in 1..4 {
        let rate = if i == 3 { 1. / 32. } else { 1. / 64. };
        let left = rate * (grid[i + 1] - grid[i]);
        let right = rate * (grid[i] - grid[i - 1]);
        q[i] -= left + right;
        q[i - 1] += left;
        q[i + 1] += right;
    }
    let law = ql_ad::try_entropy_martingale(&p, &q, &grid, &grid, 100).unwrap();
    for j in [0, 4] {
        close(law.log_target[j], q[j].ln());
    }
    // State zero is absorbing. All other arrivals at zero cost the
    // put spread at strike one, even when that spread is barely visible.
    let extra: f64 = law.coupling[1..].iter().map(|row| row[0]).sum();
    close(extra / (d / 64.), 1.);
}

#[test]
fn finite_transport_with_signed_costs_zero_masses_and_different_scales() {
    for s in [1e-120, 1., 1e150] {
        let table = [vec![3. * s, -s, 0.], vec![0., s, 3. * s]];
        let b = try_transport_bounds(&[0.4, 0.6], &[0.25, 0.75, 0.], &table, None).unwrap();
        close(b.lower.value / s, -0.05);
        close(b.upper.value / s, 1.2);
    }
    let b = try_transport_bounds(&[1.], &[1.], &[vec![2.]], Some((&[0.], &[0.]))).unwrap();
    close(b.lower.value, 2.);
    close(b.upper.value, 2.);
}

#[test]
fn ordinary_bounds_keep_the_small_loss_and_its_dual_hedge() {
    let p = [0.5; 2];
    for (high, low) in [(1e300, 1e180), (1e308, 1e-300)] {
        for i in [0, 1] {
            let mut costs = [vec![high, 0.], vec![low, 0.]];
            costs.swap(0, i);
            let b = try_transport_bounds(&p, &p, &costs, None).unwrap();
            for (bound, k, sign) in [(b.lower, 1 - i, 1.), (b.upper, i, -1.)] {
                assert_eq!(bound.value, 0.5 * costs[k][0]);
                assert_eq!(bound.coupling[k], [0.5, 0.]);
                assert_eq!(bound.coupling[1 - k], [0., 0.5]);
                for (i, row) in costs.iter().enumerate() {
                    for (j, &cost) in row.iter().enumerate() {
                        let hedge = bound.source_potentials[i] + bound.target_potentials[j];
                        assert!(sign * (cost - hedge) >= 0.);
                        if bound.coupling[i][j] > 0. {
                            assert_eq!(hedge, cost);
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn rare_default_preserves_the_cheapest_path_in_either_orientation() {
    let p = [1. / 3.; 3];
    for pd in [1e-14, 1e-200] {
        let q = [pd, 1. - pd];
        for mut loss in [[1e30, 1e-90, 2e-90], [-1e30, -1e-90, -2e-90]] {
            for _ in 0..3 {
                let costs = loss.map(|v| vec![v, 0.]);
                let transposed = [loss.to_vec(), vec![0.; 3]];
                for b in [
                    try_transport_bounds(&p, &q, &costs, None),
                    try_transport_bounds(&q, &p, &transposed, None),
                ] {
                    let b = b.unwrap();
                    let lo = loss.into_iter().fold(f64::INFINITY, f64::min);
                    let hi = loss.into_iter().fold(f64::NEG_INFINITY, f64::max);
                    assert_eq!((b.lower.value, b.upper.value), (pd * lo, pd * hi));
                }
                loss.rotate_left(1);
            }
        }
    }
}

#[test]
fn repeated_path_masses_do_not_erase_a_rare_default() {
    let p = [1. / 185.; 185];
    let q = [1e-14, 1. - 1e-14];
    let costs: Vec<_> = (1..=185).map(|i| vec![f64::from(i), 0.]).collect();
    let b = try_transport_bounds(&p, &q, &costs, None).unwrap();
    assert_eq!(b.lower.value, q[0]);
    assert_eq!(b.upper.value, 185. * q[0]);
}

#[test]
fn sub_tolerance_bucket_preserves_its_allocation_and_value() {
    let p = [0.25, 0.25, 0.5];
    let q = [1e-200, 0.25, 0.75];
    let costs = [
        vec![1e200, 4., 0.],
        vec![2e200, 3., 0.],
        vec![3e200, 2., 0.],
    ];
    let b = try_transport_bounds(&p, &q, &costs, None).unwrap();
    // Both first choices fit. The small probability still accounts for
    // one unit at the minimum and three units at the maximum.
    assert_eq!(b.lower.coupling[0][0], q[0]);
    assert_eq!(b.upper.coupling[2][0], q[0]);
    close(b.lower.value, 1.5);
    close(b.upper.value, 4.);
}

#[test]
fn binary_transport_resolves_differences_in_cost_and_mass_before_rounding() {
    let costs = [vec![1e30, 1.], vec![1e30, 2.]];
    let b = try_transport_bounds(&[0.5; 2], &[0.5; 2], &costs, None).unwrap();
    assert_eq!(b.lower.coupling[0], [0., 0.5]);
    assert_eq!(b.upper.coupling[0], [0.5, 0.]);

    // The cheap prefix exceeds half the law by less than one ulp.
    let tail = 2_f64.powi(-80);
    let bridge = 2_f64.powi(-27);
    let p = [0.25, tail, 0.25, bridge - tail, 0.5 - bridge];
    let costs = [0., 1., 2., 3., 4.].map(|v| vec![v, 0.]);
    let b = try_transport_bounds(&p, &[0.5; 2], &costs, None).unwrap();
    assert_eq!(b.lower.coupling[2][1], tail);
    assert_eq!(b.upper.coupling[2][0], tail);
}

#[test]
fn cancelling_fixed_legs_cannot_hide_a_choice_between_smaller_payoffs() {
    let p = [0.25; 4];
    for (cash, unit) in [(1e30, 1.), (1e300, 1e-300)] {
        let row = [unit, 2. * unit, 3. * unit, 4. * unit];
        let mut backwards = row;
        backwards.reverse();
        let costs = [[cash; 4], [-cash; 4], row, backwards];
        for table in [
            costs.map(Vec::from),
            std::array::from_fn(|j| costs.map(|r| r[j]).to_vec()),
        ] {
            // Each fixed payment has weight 1/4. The two remaining rows
            // can simultaneously take their first or their last choice.
            let b = try_transport_bounds(&p, &p, &table, None).unwrap();
            assert_eq!(b.lower.value, 0.5 * unit);
            assert_eq!(b.upper.value, 2. * unit);
        }
    }
}

#[test]
fn a_cycle_exchange_recovers_the_small_increment_between_large_signed_legs() {
    // Both third marginals are one half, so the mass in cell (2,2)
    // equals the total mass in the top-left 2x2 square. Large payments
    // can at best cancel. Pair the first two rows with column 2 to earn
    // the unit payoff on the full first row.
    let p = [0.25, 0.25, 0.5];
    let costs = [vec![1e30, 0., 1.], vec![0.; 3], vec![0., 0., -1e30]];
    let b = try_transport_bounds(&p, &p, &costs, None).unwrap();
    assert_eq!(b.lower.value, -5e29);
    assert_eq!(b.upper.value, 0.25);
    assert_eq!(b.upper.coupling[0][2], 0.25);

    // Every cell is large. The first fixed cashflow differs by one tick
    // in just one state, which can be assigned all or none of its row.
    let h = 2_f64.powi(100);
    let mut fixed = [vec![h; 4], vec![-h; 4], vec![h; 4], vec![-h; 4]];
    fixed[0][0] = h.next_up();
    let b = try_transport_bounds(&[0.25; 4], &[0.25; 4], &fixed, None).unwrap();
    assert_eq!(b.lower.value, 0.);
    assert_eq!(b.upper.value, 0.25 * (h.next_up() - h));
}

#[test]
fn a_fixed_payment_preserves_ordinary_and_martingale_digital_bounds() {
    let p = [0.5, 0.5, 0.];
    let q = [0.375, 0.25, 0.375];
    let x = [0.5, 1.5, 1.];
    let y = [0., 1., 2.];
    // At X = 1/2 the martingale row is (t, 3/4 - 2t, t - 1/4).
    // The column masses then give 1/4 <= t <= 3/8.
    for (martingale, lo) in [(true, 0.25), (false, 0.)] {
        for cash in [1e11, -1e11, 1e14, -1e14] {
            let mut table = [vec![cash; 3], vec![cash; 3], vec![cash; 3]];
            table[0][0] += 1.;
            table[2][2] = -1e19;
            let b = try_transport_bounds(&p, &q, &table, martingale.then_some((&x, &y))).unwrap();
            for (opt, expected, sign) in [(b.lower, lo, -1.), (b.upper, q[0], 1.)] {
                close(opt.value - cash, expected);
                close(opt.coupling[0][0], expected);
                for (i, &s) in x.iter().enumerate() {
                    for (j, &t) in y.iter().enumerate() {
                        let hedge = opt.source_potentials[i]
                            + opt.target_potentials[j]
                            + opt.delta[i] * (t - s);
                        assert!(sign * (hedge - table[i][j]) >= 0.);
                        if opt.coupling[i][j] > 0. {
                            assert_eq!(hedge, table[i][j]);
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn reject_invalid_masses_and_impossible_martingales() {
    let v = [vec![0.; 2], vec![1.; 2]];
    let q = [0.5; 2];
    let solve = |p: &[f64], x: &[f64]| try_transport_bounds(p, &q, &v, Some((x, &[1., 2.])));
    assert_eq!(solve(&q, &[0., 3.]), Err(TransportError::Infeasible));
    assert_eq!(solve(&q, &[1., 3.]), Err(TransportError::Infeasible));
    for p in [[-0.1, 1.1], [f64::NAN, 0.], [0.2; 2], [f64::MAX; 2]] {
        assert!(solve(&p, &[1., 2.]).is_err());
    }
    assert!(solve(&q, &[1.]).is_err());
    assert!(try_transport_bounds(&q, &q, &[vec![0.]], None).is_err());
    // At the upper endpoint every row must stay put, even if the
    // contradictory target mass is below the absolute mean tolerance.
    assert!(
        ql_ad::try_entropy_martingale(&[1.], &[1e-14, 1. - 1e-14], &[1.], &[0., 1.], 50).is_err()
    );
}

#[test]
fn entropy_enforces_row_means_contacts_and_ift() {
    use ql_ad::{Dual2, Real, try_entropy_martingale};
    // Rows of the form q[j]*exp(a[i]+b[j]+h[i]*(y[j]-x[i])) satisfy
    // the entropy KKT equations. Construct an exact, asymmetric solution.
    fn law<T: Real>(d: T) -> ql_ad::EntropyMartingale<T> {
        let c = T::from_f64;
        let y = [c(0.), c(1.), c(2.)];
        let q = [c(0.35), c(0.35), c(0.30)];
        try_entropy_martingale(&[c(0.5); 2], &q, &[d, c(1.9) - d], &y, 80).unwrap()
    }
    let d = Dual2::<1>::variable(0.45, 0);
    let r = law(d);
    let w = r.coupling[0][0];
    assert!(r.marginal_error < 1e-12 && r.martingale_error < 1e-12);
    let log_ratio: Vec<_> = (0..3)
        .map(|j| (r.coupling[0][j].val / r.coupling[1][j].val).ln())
        .collect();
    close(log_ratio[0] - 2. * log_ratio[1] + log_ratio[2], 0.);
    let h = 1e-4;
    let (a, b) = (law(0.45 - h).coupling[0][0], law(0.45 + h).coupling[0][0]);
    assert!((w.d1[0] - (b - a) / (2. * h)).abs() < 1e-7);
    assert!((w.d2[0][0] - (b - 2. * w.val + a) / (h * h)).abs() < 2e-6);
    let r = try_entropy_martingale(
        &[0.4, 0.2, 0.4],
        &[0.2, 0.6, 0.2],
        &[0.5, 1., 1.5],
        &[0., 1., 2.],
        50,
    )
    .unwrap();
    // Equal call prices at one imply zero crossing mass in both directions.
    assert_eq!(r.coupling[1], vec![0., 0.2, 0.]);
    close(r.coupling[0][0], 0.2);
    close(r.coupling[2][2], 0.2);
    assert_eq!(r.coupling[0][2], 0.);
    assert_eq!(r.coupling[2][0], 0.);
    // Close to a contact, the only outgoing mass from the middle state
    // to either endpoint is exactly z - 0.2. Its curvature is zero.
    let c = Dual2::<1>::from_value;
    let z = Dual2::<1>::variable(0.2 + 1e-8, 0);
    let g = [c(0.8), c(1.), c(1.2)];
    let near = try_entropy_martingale(
        &[c(0.2), c(0.6), c(0.2)],
        &[z, c(1.) - z * 2., z],
        &g,
        &g,
        100,
    )
    .unwrap()
    .coupling[1][2];
    close(near.val, z.val - 0.2);
    close(near.d1[0], 1.);
    assert!(near.d2[0][0].abs() < 1e-6);
    assert!(try_entropy_martingale(&[0.5; 2], &[0.5; 2], &[-2., 2.], &[-1., 1.], 50).is_err());
}

#[test]
fn nested_entropy_and_forward_hedges_obey_their_defining_equations() {
    use ql_ad::{
        Dual2, Jet1, MotSuperReplicationIftSpec, Real, try_entropy_martingale,
        try_solve_mot_super_replication_bounds_and_ift,
    };
    type J = Jet1<Dual2<1>>;
    let c = J::from_f64;
    let a = J::variable(Dual2::variable(0.35, 0));
    let law = try_entropy_martingale(
        &[c(0.5); 2],
        &[a, c(1.) - a * 2., a],
        &[0.5, 1.5].map(c),
        &[0., 1., 2.].map(c),
        100,
    )
    .unwrap();
    // Reflection and the conditional mean fix P(X=0.5,Y=2) = (a−1/4)/2.
    let mass = law.coupling[0][2];
    close(mass.val(), 0.05);
    close(mass.dv.val, 0.5);
    close(mass.dv.d2[0][0], 0.);

    let h = J::variable(Dual2::variable(0.2, 0));
    let market = try_solve_mot_super_replication_bounds_and_ift(&MotSuperReplicationIftSpec {
        support_grid: vec![c(1.) - h, c(1.), c(1.) + h],
        marginal_t1_probs: [0.2, 0.6, 0.2].map(c).to_vec(),
        marginal_t2_probs: [0.25, 0.5, 0.25].map(c).to_vec(),
        forward_start_strike: c(1.1),
        entropic_regularization_eps: c(0.002),
    })
    .unwrap();
    // All three cells in the middle row have positive weight. The hedge
    // must replicate the piecewise-linear payoff on each of them.
    for (j, sign) in [-1., 0., 1.].into_iter().enumerate() {
        let hedge = market.dual_static_potentials_u[1]
            + market.dual_static_potentials_v[j]
            + market.martingale_delta_hedge_h[1] * h * sign;
        close(hedge.val(), (sign * 0.2 - 0.1).max(0.));
        close(hedge.dv.val, sign.max(0.));
        close(hedge.dv.d2[0][0], 0.);
    }
}

#[test]
fn forward_start_checked_price_hedge_and_mixed_risk() {
    use ql_ad::{
        Dual2, MotSuperReplicationIftSpec, try_solve_mot_super_replication_bounds_and_ift,
    };
    let c = Dual2::<2>::from_value;
    let k = Dual2::<2>::variable(1.1, 0);
    let p = Dual2::<2>::variable(0.25, 1);
    let mut s = MotSuperReplicationIftSpec {
        support_grid: vec![c(0.8), c(1.), c(1.2)],
        marginal_t1_probs: vec![c(0.2), c(0.6), c(0.2)],
        marginal_t2_probs: vec![p, c(1.) - p * 2., p],
        forward_start_strike: k,
        entropic_regularization_eps: c(0.002),
    };
    let r = try_solve_mot_super_replication_bounds_and_ift(&s).unwrap();
    // The endpoints are absorbing. Only a move from 1 to 1.2 pays.
    for a in [
        r.super_replication_upper_bound,
        r.sub_replication_lower_bound,
        r.entropic_mot_price,
    ] {
        close(a.val, 0.005);
        close(a.d1[0], -0.05);
        close(a.d1[1], 0.1);
        close(a.d2[0][1], -1.);
    }
    for (i, &x) in [0.8_f64, 1., 1.2].iter().enumerate() {
        for (j, &y) in [0.8_f64, 1., 1.2].iter().enumerate() {
            let hedge = r.dual_static_potentials_u[i].val
                + r.dual_static_potentials_v[j].val
                + r.martingale_delta_hedge_h[i].val * (y - x);
            assert!(hedge + 1e-12 >= (y / x - 1.1).max(0.));
        }
    }
    s.marginal_t1_probs = vec![c(0.2), c(0.5), c(0.3)];
    assert!(try_solve_mot_super_replication_bounds_and_ift(&s).is_err());
}

#[test]
fn forward_start_keeps_the_one_tick_payoff_and_common_shift_risk() {
    use ql_ad::{
        Dual2, MotSuperReplicationIftSpec, try_solve_mot_super_replication_bounds_and_ift,
    };
    let c = Dual2::<1>::from_value;
    let x = Dual2::variable(7., 0);
    let tick = 2_f64.powi(-50);
    let expected = c(0.5 * tick) / x;
    let s = MotSuperReplicationIftSpec {
        support_grid: vec![x - tick, x, x + tick],
        marginal_t1_probs: vec![c(0.), c(1.), c(0.)],
        marginal_t2_probs: vec![c(0.5), c(0.), c(0.5)],
        forward_start_strike: c(1.),
        entropic_regularization_eps: c(0.002),
    };
    let r = try_solve_mot_super_replication_bounds_and_ift(&s).unwrap();
    for a in [
        r.super_replication_upper_bound,
        r.sub_replication_lower_bound,
        r.entropic_mot_price,
    ] {
        close(a.val / expected.val, 1.);
        close(a.d1[0] / expected.d1[0], 1.);
        close(a.d2[0][0] / expected.d2[0][0], 1.);
    }
}

#[test]
fn forward_start_strike_sensitivity_is_independent_of_spot_units() {
    use ql_ad::{Dual, MotSuperReplicationIftSpec, try_solve_mot_super_replication_bounds_and_ift};
    let c = Dual::<1>::from_value;
    for scale in [1e-10, 1., 1e10] {
        let s = MotSuperReplicationIftSpec {
            support_grid: [0.7, 0.8, 0.9, 1.].map(|x| c(scale * x)).to_vec(),
            marginal_t1_probs: vec![c(0.25); 4],
            marginal_t2_probs: [0.28075, 0.225, 0.20775, 0.2865].map(c).to_vec(),
            forward_start_strike: Dual::variable(1.03, 0),
            entropic_regularization_eps: c(0.002),
        };
        let r = try_solve_mot_super_replication_bounds_and_ift(&s).unwrap();
        // The maximizing law moves 0.03075 and 0.0365 one step up.
        close(r.super_replication_upper_bound.d[0], -0.06725);
    }
}

#[test]
fn inert_states_cannot_set_payoff_or_moment_scales() {
    let mass = [0.5, 0.5, 0.];
    let costs = [vec![1., 0., 1e12], vec![0., 1., 0.], vec![0.; 3]];
    let grid = [1., 2., 1e14];
    let ordinary = try_transport_bounds(&mass, &mass, &costs, None).unwrap();
    close(ordinary.lower.value, 0.);
    close(ordinary.upper.value, 1.);
    let b = try_transport_bounds(&mass, &mass, &costs, Some((&grid, &grid))).unwrap();
    for opt in [&b.lower, &b.upper] {
        close(opt.value, 1.);
    }
    let r = ql_ad::try_entropy_martingale(&mass, &mass, &grid, &[0., 3., 1e14], 80).unwrap();
    close(r.coupling[0][0], 1. / 3.);
    close(r.coupling[1][0], 1. / 6.);
    assert_eq!(r.coupling[2], vec![0.; 3]);
    for a in [1e-12, 1e-14] {
        let r = ql_ad::try_entropy_martingale(
            &[a, 1. - a],
            &[0.5 + 0.4 * a, 0.5 - 0.4 * a],
            &[0.1, 0.5],
            &[0., 1.],
            80,
        )
        .unwrap();
        close(r.coupling[0][1] / a, 0.1);
        let endpoint =
            ql_ad::try_entropy_martingale(&[0.5; 2], &[0.5; 2], &[a, 1. - a], &[0., 1.], 80)
                .unwrap();
        close(endpoint.coupling[0][1] / a, 0.5);
        let b = try_transport_bounds(
            &[a, 1. - a],
            &[0.5 + 0.4 * a, 0.5 - 0.4 * a],
            &[vec![0., 1.], vec![0., 0.]],
            Some((&[0.1, 0.5], &[0., 1.])),
        )
        .unwrap();
        for v in [b.lower.value, b.upper.value] {
            close(v / a, 0.1);
        }
    }
}

#[test]
fn unique_laws_replicate_on_support_and_cover_null_states() {
    let x = [-2., -1., 0., 1., 3.];
    let costs = [
        vec![1., -2., 3., 5., 4.],
        vec![4., 3., -4., 1., -3.],
        vec![2., -3., 5., 1., 4.],
        vec![3., 1., -5., 3., 2.],
        vec![4., -1., 1., -3., -2.],
    ];
    let p = [0.25, 0., 0.5, 0., 0.25];
    let q = [0.25, 0., 0.25, 0.5, 0.];
    for (source, target, value) in [
        (p, p, 2.25),
        ([0., 0., 1., 0., 0.], q, 2.25),
        (q, [0.6, 0., 0., 0., 0.4], 0.25 + 0.25 * 2.8 + 0.5 * 2.4),
    ] {
        let b = try_transport_bounds(&source, &target, &costs, Some((&x, &x))).unwrap();
        for (opt, s) in [(b.lower, 1.), (b.upper, -1.)] {
            close(opt.value, value);
            for (i, &a) in x.iter().enumerate() {
                for (j, &z) in x.iter().enumerate() {
                    let h = opt.source_potentials[i]
                        + opt.target_potentials[j]
                        + opt.delta[i] * (z - a);
                    assert!(s * (h - costs[i][j]) <= 1e-12);
                    if opt.coupling[i][j] > 0. {
                        close(h, costs[i][j]);
                    }
                }
            }
        }
    }
}

#[test]
fn unique_law_keeps_cancelling_cashflows_and_rejects_one_sided_tail() {
    let x = [-1., 0., 1.];
    let costs = [vec![1e30, 2., -1e30]];
    let b = try_transport_bounds(&[1.], &[0.25, 0.5, 0.25], &costs, Some((&[0.], &x))).unwrap();
    assert_eq!(b.lower.value, 1.);
    assert_eq!(b.upper.value, 1.);
    assert!(
        try_transport_bounds(&[1.], &[0., 1. - 1e-14, 1e-14], &costs, Some((&[0.], &x))).is_err()
    );
}
