use ql_mc::{
    BridgeOrdering, BridgeUnits, BrownianSequence, QmcError, SobolBrownianGenerator, SobolFamily,
    SobolPathError,
};

#[test]
fn ql_raw_and_scrambled_jaeckel_bridge_values() {
    // deb55dc SobolBrownianGenerator and Burley2020SobolBrownianGenerator:
    // 3 factors x 5 steps, diagonal, ordinal 3, seeds 17 (directions) / 26 (scramble).
    for (sequence, first, last) in [
        (
            BrownianSequence::Sobol {
                family: SobolFamily::Jaeckel,
                direction_seed: 17,
            },
            [0.845445959390434, 0.712884504023525, -0.3311043395657384],
            [1.0241975154593534, -0.46731997932682634, 0.8491001437846131],
        ),
        (
            BrownianSequence::Burley {
                family: SobolFamily::Jaeckel,
                direction_seed: 17,
                scramble_seed: 26,
            },
            [-1.2345008717605332, -1.2984839209502301, 0.8415255023050721],
            [
                -1.403801382272658,
                1.444_934_986_839_198,
                -1.7020241171714983,
            ],
        ),
    ] {
        let mut genr = SobolBrownianGenerator::try_new(
            3,
            vec![1., 2., 3., 4., 5.],
            BridgeOrdering::Diagonal,
            BridgeUnits::Normalized,
            sequence,
        )
        .unwrap();
        assert_eq!(
            genr.next_step(&mut [0.; 3]),
            Err(SobolPathError::NoPendingStep)
        );
        let mut previous = vec![];
        for _ in 0..4 {
            previous = genr.next_path().unwrap().to_vec();
        }
        for (&a, b) in previous[..3]
            .iter()
            .zip(first)
            .chain(previous[12..].iter().zip(last))
        {
            assert!((a - b).abs() < 1e-8);
        }
        let mut bad = [7.; 2];
        assert!(genr.next_step(&mut bad).is_err());
        assert_eq!(bad, [7.; 2]);
        for chunk in previous.as_chunks::<3>().0 {
            let mut step = [0.; 3];
            genr.next_step(&mut step).unwrap();
            assert_eq!(step, *chunk);
        }
        assert_eq!(
            genr.next_step(&mut [0.; 3]),
            Err(SobolPathError::NoPendingStep)
        );
        genr.seek(3).unwrap();
        assert_eq!(genr.next_path().unwrap(), previous);
        genr.seek(u32::MAX - 1).unwrap();
        genr.next_path().unwrap();
        assert_eq!(genr.next_ordinal(), u32::MAX);
        assert_eq!(
            genr.next_path(),
            Err(SobolPathError::Sequence(QmcError::Exhausted))
        );
        assert_eq!(
            genr.next_step(&mut [0.; 3]),
            Err(SobolPathError::NoPendingStep)
        );
    }
}

#[test]
fn uneven_times_and_checked_construction() {
    let raw = BrownianSequence::Sobol {
        family: SobolFamily::JoeKuoD6,
        direction_seed: 0,
    };
    assert!(
        SobolBrownianGenerator::try_new(
            0,
            vec![1.],
            BridgeOrdering::Steps,
            BridgeUnits::Physical,
            raw
        )
        .is_err()
    );
    assert!(
        SobolBrownianGenerator::try_new(
            usize::MAX,
            vec![1., 2.],
            BridgeOrdering::Steps,
            BridgeUnits::Physical,
            raw
        )
        .is_err()
    );
    assert!(
        SobolBrownianGenerator::try_new(
            2,
            vec![1., 0.5],
            BridgeOrdering::Steps,
            BridgeUnits::Physical,
            raw
        )
        .is_err()
    );
    for order in [
        BridgeOrdering::Factors,
        BridgeOrdering::Steps,
        BridgeOrdering::Diagonal,
    ] {
        let times = vec![0.01, 0.15, 0.26, 0.9, 1.7];
        let mut a =
            SobolBrownianGenerator::try_new(2, times.clone(), order, BridgeUnits::Physical, raw)
                .unwrap();
        let mut b =
            SobolBrownianGenerator::try_new(2, times.clone(), order, BridgeUnits::Normalized, raw)
                .unwrap();
        for _ in 0..8 {
            let va = a.next_path().unwrap();
            let vb = b.next_path().unwrap();
            let mut t0 = 0.;
            for (j, &t) in times.iter().enumerate() {
                for f in 0..2 {
                    let k = j * 2 + f;
                    assert!((va[k] - vb[k] * (t - t0).sqrt()).abs() < 1e-15);
                }
                t0 = t;
            }
        }
    }
}

#[test]
fn correlated_two_asset_geometric_average_on_eight_fixings() {
    // Live C++ generator values for this exact simulated payoff and four
    // scrambles. Independent joint-lognormal closed-form price: 3.0490738183.
    let n = 8;
    let times: Vec<_> = (1..=n).map(|i| i as f64 / n as f64).collect();
    let mut total = 0.;
    for (seed, reference) in [
        (17, 3.042875255009062),
        (413, 3.0544457516299532),
        (999, 3.0537958957803943),
        (1111, 3.0564491787536827),
    ] {
        let mut g = SobolBrownianGenerator::try_new(
            2,
            times.clone(),
            BridgeOrdering::Diagonal,
            BridgeUnits::Physical,
            BrownianSequence::Burley {
                family: SobolFamily::JoeKuoD6,
                direction_seed: 71,
                scramble_seed: seed,
            },
        )
        .unwrap();
        let mut sum = 0.;
        for _ in 0..4096 {
            let (mut x, mut y, mut lg) = (100f64.ln(), 83f64.ln(), 0.);
            for z in g.next_path().unwrap().as_chunks::<2>().0 {
                x += (0.03 - 0.01 - 0.5 * 0.18 * 0.18) / 8. + 0.18 * z[0];
                y += (0.03 - 0.015 - 0.5 * 0.32 * 0.32) / 8.
                    + 0.32 * (-0.45 * z[0] + (1. - 0.45f64.powi(2)).sqrt() * z[1]);
                lg += (0.6 * x + 0.4 * y) / 8.;
            }
            sum += (lg.exp() - 92.).max(0.);
        }
        let pv = (-0.03f64).exp() * sum / 4096.;
        assert!((pv - reference).abs() < 1e-7, "{pv} vs {reference}");
        total += pv;
    }
    assert!((total / 4. - 3.0490738183087576).abs() < 0.005);
}
