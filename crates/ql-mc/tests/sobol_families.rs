use ql_mc::{QmcError, SobolFamily, SobolGenerator, SobolOrder};

#[test]
fn jaeckel_tabulated_prefix_and_seeded_fallback_match_quantlib() {
    // Current QuantLib default with dimensions straddling the book's last row.
    for (seed, after32, at64) in [
        (1, 4_152_000_512, 1_726_513_152),
        (19, 3_285_876_736, 1_053_917_184),
        (491, 987_332_608, 4_190_076_928),
    ] {
        let g = SobolGenerator::try_with_family(64, SobolFamily::Jaeckel, seed).unwrap();
        let mut raw = [0; 64];
        g.try_point_u32_at(123456, SobolOrder::Gray, &mut raw)
            .unwrap();
        assert_eq!(
            [raw[0], raw[2], raw[31], raw[32], raw[63]],
            [113_803_264, 3_332_931_584, 3_059_843_072, after32, at64]
        );
    }
    assert!(SobolGenerator::try_with_family(32, SobolFamily::Jaeckel, 0).is_ok());
    assert_eq!(
        SobolGenerator::try_with_family(33, SobolFamily::Jaeckel, 0),
        Err(QmcError::InvalidSeed)
    );
}

#[test]
fn unit_free_numerators_and_legacy_d6_are_distinct() {
    let g = SobolGenerator::try_with_family(33, SobolFamily::Unit, 0).unwrap();
    let mut p = [0; 33];
    for (order, expected) in [
        (
            SobolOrder::Gray,
            [4_278_255_615, 2_485_456_465, 920_510_897, 67_201_649],
        ),
        (
            SobolOrder::Binary,
            [1_426_085_205, 1_960_512_447, 332_425_487, 3_329_503_247],
        ),
    ] {
        g.try_point_u32_at(0xfffffff0, order, &mut p).unwrap();
        assert_eq!([p[2], p[8], p[31], p[32]], expected);
    }
    assert_eq!(
        SobolGenerator::try_with_family(64, SobolFamily::JoeKuoD6, 491).unwrap(),
        SobolGenerator::new(64)
    );
    for n in [0, 21201] {
        assert_eq!(
            SobolGenerator::try_with_family(n, SobolFamily::Unit, 1),
            Err(QmcError::InvalidDimension)
        );
    }
}
