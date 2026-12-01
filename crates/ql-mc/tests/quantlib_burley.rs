use ql_mc::{QmcError, QuantLibBurleySobol};

#[test]
fn pinned_raw_words_include_group_boundaries_and_mt_rollover() {
    // QuantLib deb55dc, Burley2020SobolRsg(dim, 19, JoeKuoD6, 17).
    let s = QuantLibBurleySobol::try_new(21200, 17).unwrap();
    let mut point = vec![0; s.dimension()];
    s.point_u32_at(0, &mut point).unwrap();
    assert_eq!(
        &point[..5],
        &[304029566, 2789946086, 1993355051, 4284059716, 1630777723]
    );
    assert_eq!(point[7..9], [722801218, 4265581208]);
    // This ordinal shuffles to u32::MAX. QuantLib's binary rank + 1
    // wraps to zero, while the output coordinates are still scrambled.
    s.point_u32_at(1_066_172_144, &mut point).unwrap();
    assert_eq!(
        &point[..5],
        &[1985007553, 582857451, 1603118885, 1342990066, 31541477]
    );
    s.point_u32_at(1234567, &mut point).unwrap();
    assert_eq!(
        [
            point[63],
            point[64],
            point[251],
            point[2495],
            point[2496],
            point[21199]
        ],
        [
            1669898828, 1971197011, 3510235385, 785796319, 1977211269, 243229228
        ]
    );
    s.point_u32_at(u32::MAX - 1, &mut point).unwrap();
    assert_eq!(point[21199], 1311056036);
    assert_eq!(s.next_ordinal(), 0);
}

#[test]
fn seek_and_sequential_access_share_midpoint_normalization_without_wrapping() {
    assert!(matches!(
        QuantLibBurleySobol::try_new(4, 0),
        Err(QmcError::InvalidSeed)
    ));
    assert!(matches!(
        QuantLibBurleySobol::try_new(0, 7),
        Err(QmcError::InvalidDimension)
    ));
    let mut s = QuantLibBurleySobol::try_new(2, 17).unwrap();
    let mut unchanged = [91u32];
    assert_eq!(s.next_u32(&mut unchanged), Err(QmcError::BufferLength));
    assert_eq!(unchanged, [91]);
    assert_eq!(s.next_ordinal(), 0);
    s.seek(1);
    let mut u = [0.; 2];
    s.next_point(&mut u).unwrap();
    assert_eq!(
        u,
        [3243999173u32, 3953918145u32].map(|x| (f64::from(x) + 0.5) * 2.0_f64.powi(-32))
    );
    s.seek(u32::MAX - 1);
    let mut n = [0.; 2];
    let mut other = [0.; 2];
    s.normal_point_at(u32::MAX - 1, &mut other).unwrap();
    s.next_normal_point(&mut n).unwrap();
    assert!(n.iter().all(|v| v.is_finite()));
    assert_eq!(n, other);
    assert_eq!(s.next_normal_point(&mut n), Err(QmcError::Exhausted));
    assert_eq!(
        s.point_u32_at(u32::MAX, &mut [0; 2]),
        Err(QmcError::Exhausted)
    );
    assert_eq!(s.next_ordinal(), u32::MAX);
    assert_eq!(n, other);
    s.seek(0);
    let mut raw = [0; 2];
    s.next_u32(&mut raw).unwrap();
    assert_eq!(raw, [304029566, 2789946086]);
}

#[test]
fn dyadic_strata_and_exchange_option_match_cpp_replications() {
    let mut means = 0.;
    let n = 4096usize;
    for (seed, expected) in [
        (1, 14.309840625133619),
        (17, 14.309455156828864),
        (43, 14.313347597008226),
        (53, 14.303367017326634),
    ] {
        let s = QuantLibBurleySobol::try_new(2, seed).unwrap();
        let mut occ = vec![[0u16; 2]; n];
        let mut total = 0.;
        for i in 0..n as u32 {
            let mut words = [0; 2];
            s.point_u32_at(i, &mut words).unwrap();
            for j in 0..2 {
                occ[(words[j] >> 20) as usize][j] += 1;
            }
            let mut z = [0.; 2];
            s.normal_point_at(i, &mut z).unwrap();
            let a = 100. * (0.2 * z[0] - 0.02).exp();
            let b = 100. * (0.3 * z[1] - 0.045).exp();
            total += (a - b).max(0.);
        }
        // C++ shuffled skipTo uses rank+1: the second coordinate can miss
        // one stratum across the dyadic block boundary.
        assert!(occ.iter().all(|b| b[0] == 1));
        assert_eq!(occ.iter().filter(|b| b[1] == 0).count(), 1);
        let mean = total / n as f64;
        assert!(
            (mean - expected).abs() < 5e-7,
            "{seed}: {mean} vs {expected}"
        );
        means += mean / 4.;
    }
    let margrabe = 100. * (2. * ql_math::norm_cdf(0.5 * 0.13_f64.sqrt()) - 1.);
    assert!((means - margrabe).abs() < 0.01, "{means} vs {margrabe}");
}
