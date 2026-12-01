use ql_mc::{BurleyOwenSobol, MAX_SOBOL_DIMENSION, QmcError, SobolGenerator, SobolOrder};

#[test]
fn high_dimensional_raw_directions_match_quantlib_d6() {
    // Compiled QuantLib deb55dc, coordinates 1, 65, 252, 1000, 1800, 21200
    // (one-based), at the given rank (= QuantLib skipTo argument plus one).
    const COORDS: [usize; 6] = [0, 64, 251, 999, 1799, 21199];
    let g = SobolGenerator::try_new(MAX_SOBOL_DIMENSION).unwrap();
    let mut out = vec![0; g.dimension];
    for (rank, order, want) in [
        (
            123456789,
            SobolOrder::Binary,
            [
                2830359264, 2267322464, 2555362784, 3020893152, 3186959136, 2914541088,
            ],
        ),
        (
            123456789,
            SobolOrder::Gray,
            [
                4191448864, 3779691936, 1338550432, 237204896, 3030053856, 365200608,
            ],
        ),
        (
            u32::MAX,
            SobolOrder::Gray,
            [1, 3615509137, 193072603, 1909304039, 3289814791, 1083566521],
        ),
        (
            u32::MAX,
            SobolOrder::Binary,
            [
                4294967295, 761915779, 3330298781, 4017525573, 2804018445, 2060019963,
            ],
        ),
    ] {
        g.try_point_u32_at(rank, order, &mut out).unwrap();
        assert_eq!(COORDS.map(|d| out[d]), want);
        // Tiered decompression changes cost, not the projection onto fewer dimensions.
        for n in [2, 64, 101, 252, 1000, 1001] {
            let small = SobolGenerator::try_new(n).unwrap();
            let mut subset = vec![0; n];
            small.try_point_u32_at(rank, order, &mut subset).unwrap();
            assert_eq!(subset, &out[..n]);
        }
    }
}

#[test]
fn prefix_writes_leave_the_entire_gray_sequence_in_sync() {
    let mut gen2 = SobolGenerator::new(2);
    gen2.next_point(&mut [0.]);
    // The same raw second point under QuantLib's unshifted normalization.
    let mut unshifted = [0.; 2];
    gen2.clone()
        .try_next_uniform(ql_mc::SobolNormalization::LeftEndpoint, &mut unshifted)
        .unwrap();
    assert_eq!(unshifted, [0.75, 0.25]);
    let mut second = [0.; 2];
    gen2.next_point(&mut second);
    assert_eq!(second, [0.75 + 2_f64.powi(-33), 0.25 + 2_f64.powi(-33)]);

    let mut g = SobolGenerator::new(65);
    let mut other = g.clone();
    let mut first = [0.; 64];
    let mut full = [0.; 65];
    for _ in 0..79 {
        g.next_normal_point(&mut first);
        other.next_normal_point(&mut full);
        assert_eq!(first, full[..64]);
    }
    g.next_point(&mut []);
    other.next_point(&mut full);
    let mut oversized = [f64::MAX; 67];
    g.next_point(&mut oversized);
    other.next_point(&mut full);
    assert_eq!(oversized[..65], full);
    assert_eq!(oversized[65..], [f64::MAX; 2]);
}

#[test]
fn seek_and_terminal_rank_are_transactional() {
    assert_eq!(SobolGenerator::try_new(0), Err(QmcError::InvalidDimension));
    assert_eq!(
        SobolGenerator::try_new(MAX_SOBOL_DIMENSION + 1),
        Err(QmcError::InvalidDimension)
    );
    let mut g = SobolGenerator::new(3);
    let mut raw = [0; 3];
    let mut lookup = [0; 3];
    for rank in [0, 31, 1 << 31, u32::MAX - 1, 0] {
        g.try_seek(rank).unwrap();
        g.try_next_u32(&mut raw).unwrap();
        g.try_point_u32_at(rank + 1, SobolOrder::Gray, &mut lookup)
            .unwrap();
        assert_eq!(raw, lookup);
        assert_eq!(g.index, u64::from(rank + 1));
    }
    g.try_seek(u32::MAX).unwrap();
    let orig = g.clone();
    let mut out = [-1.; 3];
    assert_eq!(g.try_next_point(&mut out), Err(QmcError::Exhausted));
    assert_eq!(out, [-1.; 3]);
    assert_eq!(g, orig);
    let mut out = [-1.; 2];
    assert_eq!(
        g.try_next_normal_point(&mut out),
        Err(QmcError::BufferLength)
    );
    assert_eq!(out, [-1.; 2]);
    assert_eq!(g, orig);
    g.try_seek(0).unwrap();
    assert_eq!(g.state, [0; 3]);
    g.dir_nums.pop();
    let mut output = [42; 3];
    let orig = g.clone();
    assert_eq!(g.try_next_u32(&mut output), Err(QmcError::InvalidState));
    assert_eq!(g, orig);
    assert_eq!(output, [42; 3]);
}

#[test]
fn legacy_scramble_prefix_is_unchanged_on_long_strips() {
    let small = BurleyOwenSobol::new(5, 17);
    let large = BurleyOwenSobol::new(252, 17);
    for (index, expected) in [
        (
            0,
            [4141590791u32, 3345940268, 904237732, 3452166577, 3046682493],
        ),
        (
            1,
            [1261636249, 358670672, 4129725991, 2111807689, 1147973554],
        ),
    ] {
        let mut old = [0.; 5];
        let mut new = [0.; 252];
        small.point_at(index, &mut old);
        large.point_at(index, &mut new);
        assert_eq!(
            old,
            expected.map(|u| (f64::from(u) + 0.5) * 2_f64.powi(-32))
        );
        assert_eq!(old, new[..5]);
        assert!(new.iter().all(|&p| p > 0. && p < 1.));
    }
}
