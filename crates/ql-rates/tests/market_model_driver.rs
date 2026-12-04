use ql_rates::*;

#[test]
fn conditional_snapshot_uses_next_interval_and_retains_holdings() {
    let t = [0.35, 0.75, 1.4];
    let tau = [0.43, 0.58];
    let f = [-0.01, 0.034];
    let shifts = [0.04, 0.07];
    let obs = [0.12, 0.35, 0.75];
    let g = TenorEvolutionGrid::new(&t, &obs).unwrap();
    let mut sb = vec![];
    let mut fb = vec![];
    for (h, &a) in g.first_alive().iter().enumerate() {
        let dirs = [0.07, -0.01, 0.02, 0.13];
        let b = [1, 0, 2][h];
        sb.push(SwapRateStep::constant_maturity(&tau, &shifts, 2, &dirs, a, b, 1).unwrap());
        fb.push(
            ForwardStep::new(
                &tau,
                ForwardDynamics::DisplacedLognormal(shifts.to_vec()),
                2,
                &dirs,
                a,
                b,
            )
            .unwrap(),
        );
    }
    let fw = g.clone().bind(fb).unwrap();
    let sw = g.bind_swap_rates(sb).unwrap();
    let fdriver = MarketModelDriver::Forward(&fw, ForwardScheme::PredictorCorrector);
    let sdriver = MarketModelDriver::SwapRate(&sw, ForwardScheme::PredictorCorrector);
    let mut p = MarketModelPath::new(&t, &tau, &f, 0.98).unwrap();
    let q = |x: &MarketModelPath<f64>| x.cashflow_pv(2, 1.).unwrap();
    for h in 0..3 {
        let mut copy = p.clone();
        let before = q(&p);
        assert!(
            fdriver
                .advance(&mut p, if h == 2 { 1 } else { h + 1 }, &[-0.4, 0.35])
                .is_err()
        );
        assert_eq!(q(&p), before);
        fdriver.advance(&mut p, h, &[-0.4, 0.35]).unwrap();
        sdriver.advance(&mut copy, h, &[-0.4, 0.35]).unwrap();
        assert_eq!(copy.forwards(), p.forwards());
        assert_eq!(q(&copy), q(&p));
    }
}
#[test]
fn backward_and_midpoint_schemes_are_selected_for_the_bound_interval() {
    let t = [0.25, 1.0, 1.5];
    let tau = [0.75, 0.5];
    let f = [0.014, -0.022];
    let shifts = [0.04, 0.08];
    let g = TenorEvolutionGrid::new(&t, &t[..2]).unwrap();
    let steps = (0..2)
        .map(|h| {
            ForwardStep::new(
                &tau,
                ForwardDynamics::DisplacedLognormal(shifts.to_vec()),
                1,
                &[0.3, -0.5],
                h,
                2,
            )
            .unwrap()
        })
        .collect();
    let model = g.bind(steps).unwrap();
    for scheme in [
        TerminalForwardScheme::IterativePredictorCorrector,
        TerminalForwardScheme::Balland,
        TerminalForwardScheme::IterativeBalland,
    ] {
        let d = MarketModelDriver::Terminal(&model, scheme);
        let mut p = MarketModelPath::new(&t, &tau, &f, 0.99).unwrap();
        let mut rates = f.to_vec();
        for (h, (_, step)) in model.intervals().enumerate() {
            rates = step.advance_terminal(&rates, &[-0.71], scheme).unwrap();
            d.advance(&mut p, h, &[-0.71]).unwrap();
            assert_eq!(p.forwards(), rates);
        }
    }
}
