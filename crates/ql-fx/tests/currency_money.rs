use core::cmp::Ordering;
use ql_ad::{Dual2, Real, TapeScope, TapeVar};
use ql_fx::*;

#[test]
fn rounding_modes_and_digits_match_quantlib() {
    // Exact 21 test vectors from C++ QuantLib `test-suite/rounding.cpp`.
    let cases: &[(f64, u8, [f64; 5])] = &[
        (0.86313513, 5, [0.86314, 0.86314, 0.86313, 0.86314, 0.86313]),
        (0.86313, 5, [0.86313, 0.86313, 0.86313, 0.86313, 0.86313]),
        (-7.64555346, 1, [-7.6, -7.7, -7.6, -7.6, -7.6]),
        (0.13961605, 2, [0.14, 0.14, 0.13, 0.14, 0.13]),
        (0.14344179, 4, [0.1434, 0.1435, 0.1434, 0.1434, 0.1434]),
        (-4.74315016, 2, [-4.74, -4.75, -4.74, -4.74, -4.74]),
        (
            -7.82772074,
            5,
            [-7.82772, -7.82773, -7.82772, -7.82772, -7.82772],
        ),
        (2.74137947, 3, [2.741, 2.742, 2.741, 2.741, 2.741]),
        (2.13056714, 1, [2.1, 2.2, 2.1, 2.1, 2.1]),
        (-1.06228670, 1, [-1.1, -1.1, -1.0, -1.0, -1.1]),
        (8.29234094, 4, [8.2923, 8.2924, 8.2923, 8.2923, 8.2923]),
        (7.90185598, 2, [7.90, 7.91, 7.90, 7.90, 7.90]),
        (-0.26738058, 1, [-0.3, -0.3, -0.2, -0.2, -0.3]),
        (1.78128713, 1, [1.8, 1.8, 1.7, 1.8, 1.7]),
        (4.23537260, 1, [4.2, 4.3, 4.2, 4.2, 4.2]),
        (3.64369953, 4, [3.6437, 3.6437, 3.6436, 3.6437, 3.6436]),
        (6.34542470, 2, [6.35, 6.35, 6.34, 6.35, 6.34]),
        (
            -0.84754962,
            4,
            [-0.8475, -0.8476, -0.8475, -0.8475, -0.8475],
        ),
        (4.60998652, 1, [4.6, 4.7, 4.6, 4.6, 4.6]),
        (6.28794223, 3, [6.288, 6.288, 6.287, 6.288, 6.287]),
        (7.89428221, 2, [7.89, 7.90, 7.89, 7.89, 7.89]),
    ];

    for &(x, prec, [closest, up, down, floor, ceiling]) in cases {
        assert!((Rounding::closest(prec).round(x) - closest).abs() <= 1e-15);
        assert!((Rounding::up(prec).round(x) - up).abs() <= 1e-15);
        assert!((Rounding::down(prec).round(x) - down).abs() <= 1e-15);
        assert!((Rounding::floor(prec).round(x) - floor).abs() <= 1e-15);
        assert!((Rounding::ceiling(prec).round(x) - ceiling).abs() <= 1e-15);
        assert_eq!(Rounding::none().round(x), x);
    }

    // Custom rounding digits verified against C++ QuantLib `Rounding(precision, type, digit)`.
    let cr3 = Rounding::try_new(2, RoundingType::Closest, 3).unwrap();
    assert!((cr3.round(1.233) - 1.24).abs() <= 1e-15);
    assert!((cr3.round(-1.233) - (-1.24)).abs() <= 1e-15);
    assert!((cr3.round(1.2329) - 1.23).abs() <= 1e-15);

    let ft7 = Rounding::try_new(2, RoundingType::Floor, 7).unwrap();
    assert!((ft7.round(1.237) - 1.24).abs() <= 1e-15);
    assert!((ft7.round(1.2369) - 1.23).abs() <= 1e-15);
    assert!((ft7.round(-1.237) - (-1.23)).abs() <= 1e-15);

    let ct7 = Rounding::try_new(2, RoundingType::Ceiling, 7).unwrap();
    assert!((ct7.round(1.237) - 1.23).abs() <= 1e-15);
    assert!((ct7.round(-1.237) - (-1.24)).abs() <= 1e-15);
    assert!((ct7.round(-1.2369) - (-1.23)).abs() <= 1e-15);

    assert_eq!(
        Rounding::try_new(17, RoundingType::Closest, 5),
        Err(CurrencyError::InvalidRoundingPrecision(17))
    );
    assert_eq!(
        Rounding::try_new(2, RoundingType::Closest, 10),
        Err(CurrencyError::InvalidRoundingDigit(10))
    );
}

#[test]
fn iso_currency_catalog_covers_all_quantlib_regions_and_invariants() {
    let required_codes = [
        // Americas
        "USD", "CAD", "MXN", "BRL", "ARS", "CLP", "COP", "PEN", // Europe
        "EUR", "GBP", "CHF", "SEK", "NOK", "DKK", "PLN", "CZK", "HUF", "RON", "TRY", "RUB", "ISK",
        // Asia
        "JPY", "CNY", "CNH", "HKD", "SGD", "KRW", "TWD", "INR", "IDR", "MYR", "PHP", "THB", "ILS",
        "SAR", "AED", // Oceania
        "AUD", "NZD", // Africa
        "ZAR", "BWP",
    ];
    assert_eq!(Currency::catalog().len(), required_codes.len());
    for code in required_codes {
        let c = Currency::from_code(code).unwrap_or_else(|| panic!("missing currency {code}"));
        assert_eq!(c.code(), code);
        assert_eq!(Currency::from_code(&code.to_ascii_lowercase()), Some(c));
        assert!(!c.name().is_empty());
        assert!(c.fractions_per_unit() >= 1);
    }

    // Specific QuantLib currency metadata checks.
    assert_eq!(Currency::USD.numeric_code(), 840);
    assert_eq!(Currency::USD.symbol(), "$");
    assert_eq!(Currency::USD.fraction_symbol(), "\u{00A2}");
    assert_eq!(Currency::USD.fractions_per_unit(), 100);
    assert_eq!(Currency::USD.rounding(), Rounding::none());

    assert_eq!(Currency::EUR.numeric_code(), 978);
    assert_eq!(Currency::EUR.rounding(), Rounding::closest(2));

    assert_eq!(Currency::GBP.numeric_code(), 826);
    assert_eq!(Currency::GBP.symbol(), "\u{00A3}");
    assert_eq!(Currency::GBP.fraction_symbol(), "p");

    assert_eq!(Currency::HUF.numeric_code(), 348);
    assert_eq!(Currency::HUF.fractions_per_unit(), 1);
    assert_eq!(Currency::HUF.minor_unit_precision(), 0);

    // CNY and CNH share ISO numeric code 156 in QuantLib yet must compare distinct!
    assert_eq!(Currency::CNY.numeric_code(), 156);
    assert_eq!(Currency::CNH.numeric_code(), 156);
    assert_ne!(Currency::CNY, Currency::CNH);

    // Custom currency validation.
    let kwd = Currency::try_new(
        "Kuwaiti dinar",
        "kwd",
        414,
        "KD",
        "",
        1000,
        Rounding::none(),
    )
    .expect("valid custom currency");
    assert_eq!(kwd.code(), "KWD");
    assert_eq!(kwd.minor_unit_precision(), 3);
    assert!(Currency::try_new("", "XTS", 963, "", "", 100, Rounding::none()).is_err());
    assert!(Currency::try_new("Bad", " USD ", 840, "$", "", 100, Rounding::none()).is_err());
    assert!(Currency::try_new("Bad", "USD", 840, "$", "", 0, Rounding::none()).is_err());
}

#[test]
fn custom_minor_units_quantize_on_the_actual_currency_grid() {
    let currency =
        |parts| Currency::try_new("Test", "XTS", 963, "", "", parts, Rounding::none()).unwrap();
    let quarters = currency(4);
    let amount = quarters.amount(Dual2::<1>::variable(1.26, 0));
    let closest = amount.quantize_minor_units(RoundingType::Closest).value();
    assert_eq!(closest.val, 1.25);
    assert_eq!(closest.d1, [0.0]);
    assert_eq!(
        amount.quantize_minor_units(RoundingType::None).value().d1,
        [1.0]
    );
    assert_eq!(amount.format_minor_units(), "1.25 XTS");
    assert_eq!(
        amount.quantize_minor_units(RoundingType::Up).value().val,
        1.5
    );
    assert_eq!(quarters.amount(-1.375).format_minor_units(), "-1.50 XTS");
    assert_eq!(currency(5).amount(1.18).format_minor_units(), "1.2 XTS");
    assert_eq!(currency(8).amount(1.13).format_minor_units(), "1.125 XTS");
    assert_eq!(currency(3).minor_unit_precision(), 16);
    let unit = currency(7);
    for mode in [RoundingType::Up, RoundingType::Down] {
        for n in 1..100 {
            let quantized = unit
                .amount((n as f64 - 0.1) / 7.0)
                .quantize_minor_units(mode);
            assert_eq!(quantized.quantize_minor_units(mode), quantized);
        }
    }
    let exact = 29.0_f64 / 7.0;
    assert_eq!(
        unit.amount(exact.next_up())
            .quantize_minor_units(RoundingType::Up)
            .value(),
        30.0 / 7.0
    );
    assert_eq!(
        currency(3)
            .amount(1.31)
            .quantize_minor_units(RoundingType::Closest)
            .value(),
        4.0 / 3.0
    );
    let custom = quarters.with_rounding(Rounding::down(1));
    assert_eq!(custom.amount(1.26).format_minor_units(), "1.2 XTS");
}

#[test]
fn failed_money_arithmetic_does_not_leave_tape_nodes() {
    let _guard = TapeScope::guard();
    let amount = Currency::USD.amount(TapeScope::with_active(|t| t.input(f64::MAX)));
    let usd = Currency::USD.amount(TapeScope::with_active(|t| t.input(5.0)));
    let jpy = Currency::JPY.amount(TapeVar::one());
    let negative = Currency::USD.amount(TapeVar::from_f64(-f64::MAX));
    let half = Currency::USD.amount(TapeVar::from_f64(0.5));
    let rate = ExchangeRate::new(Currency::USD, Currency::EUR, TapeVar::from_f64(2.0)).unwrap();
    let book = ExchangeRateBook::from_rates([rate.clone()]).unwrap();
    let before = TapeScope::with_active(|t| t.len());
    for result in [
        amount.convert_to(Currency::EUR, &book),
        rate.exchange(&amount),
        amount.checked_add(&amount),
        amount.checked_sub(&negative),
        amount.checked_mul(TapeVar::from_f64(2.0)),
        amount.checked_div_scalar(half.value()),
    ] {
        assert_eq!(result, Err(CurrencyError::NonFiniteAmount));
    }
    assert_eq!(
        amount.checked_ratio(&half),
        Err(CurrencyError::DivisionByZero)
    );
    assert!(usd.add_in(&jpy, Currency::EUR, &book).is_err());
    assert!(usd.sub_in(&jpy, Currency::EUR, &book).is_err());
    assert!(
        amount
            .ratio_via(&Currency::EUR.amount(TapeVar::one()), &book)
            .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    let result = usd.convert_to(Currency::EUR, &book).unwrap();
    assert_eq!(
        TapeScope::gradient_from(result.value()).gradient(usd.value()),
        2.0
    );
}

#[test]
fn failed_rate_inversion_and_triangulation_leave_the_tape_unchanged() {
    let _guard = TapeScope::guard();
    let (eur, usd, gbp) = (Currency::EUR, Currency::USD, Currency::GBP);
    let quote = |a, b, x| ExchangeRate::new(a, b, TapeScope::with_active(|t| t.input(x))).unwrap();
    let first = quote(eur, usd, 1e200);
    let second = quote(usd, gbp, 1e200);
    let tiny = quote(usd, gbp, f64::from_bits(1));
    let book = ExchangeRateBook::from_rates([first.clone(), second.clone()]).unwrap();
    let before = TapeScope::with_active(|t| t.len());
    assert_eq!(tiny.inverse(), Err(CurrencyError::InvalidRate));
    assert_eq!(
        ExchangeRate::chain(&first, &second),
        Err(CurrencyError::InvalidRate)
    );
    assert_eq!(book.lookup(eur, gbp), Err(CurrencyError::InvalidRate));
    assert!(matches!(
        book.with_rate(tiny),
        Err(CurrencyError::InvalidRate)
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
}

#[test]
fn conversion_keeps_the_requested_rounding_even_for_the_same_code() {
    let (eur, usd, gbp) = (Currency::EUR, Currency::USD, Currency::GBP);
    let target = eur.with_rounding(Rounding::down(1));
    assert_eq!(eur, target);
    let book = ExchangeRateBook::from_rates([
        ExchangeRate::new(usd, eur, 2.0).unwrap(),
        ExchangeRate::new(usd, gbp, 2.0).unwrap(),
        ExchangeRate::new(eur, Currency::CHF, 2.0).unwrap(),
    ])
    .unwrap();
    // Same currency, direct and inverse quotes, and triangulation all resolve to 2.875 EUR.
    for source in [
        eur.amount(2.875),
        usd.amount(1.4375),
        Currency::CHF.amount(5.75),
        gbp.amount(2.875),
    ] {
        let converted = source.convert_to(target, &book).unwrap();
        assert_eq!(converted.value(), 2.875);
        assert_eq!(converted.currency().rounding(), target.rounding());
        assert_eq!(
            source.convert_to_rounded(target, &book).unwrap().value(),
            2.8
        );
    }
}

#[test]
fn money_checked_arithmetic_quantization_and_explicit_conversions_match_quantlib() {
    let eur = Currency::EUR;
    let gbp = Currency::GBP;
    let usd = Currency::USD;

    // 1. Same-currency arithmetic (`testNone` from QuantLib `test-suite/money.cpp`).
    let m1 = eur.amount(50_000.0);
    let m2 = eur.amount(100_000.0);
    let m3 = eur.amount(500_000.0);
    let term1 = m1.checked_mul(3.0).unwrap();
    let term2 = m2.checked_mul(2.5).unwrap();
    let term3 = m3.checked_div_scalar(5.0).unwrap();
    let term4 = m1.checked_mul(m2.checked_ratio(&m3).unwrap()).unwrap();
    let calc = term1
        .checked_add(&term2)
        .unwrap()
        .checked_sub(&term3)
        .unwrap()
        .checked_add(&term4)
        .unwrap();
    let expected_none = 50_000.0 * 3.0 + 2.5 * 100_000.0 - 500_000.0 / 5.0 + 50_000.0 * 0.2;
    assert_eq!(calc.currency(), eur);
    assert!((calc.value() - expected_none).abs() <= 1e-10);
    assert_eq!(
        calc.checked_cmp(&eur.amount(expected_none)).unwrap(),
        Ordering::Equal
    );

    // Cross-currency arithmetic without a book is rejected.
    assert!(matches!(
        m1.checked_add(&usd.amount(10.0)),
        Err(CurrencyError::CurrencyMismatch { .. })
    ));
    assert_eq!(
        m1.checked_div_scalar(0.0),
        Err(CurrencyError::DivisionByZero)
    );
    assert_eq!(
        Money::try_new(usd, f64::NAN),
        Err(CurrencyError::NonFiniteAmount)
    );

    // Rounding & display formatting.
    let unrounded_eur = eur.amount(123.456);
    assert!((unrounded_eur.rounded().value() - 123.46).abs() <= 1e-15);
    assert_eq!(format!("{unrounded_eur}"), "123.46 EUR");
    assert_eq!(usd.amount(98.765).format_minor_units(), "98.77 USD");
    assert_eq!(Currency::HUF.amount(450.6).format_minor_units(), "451 HUF");

    // 2. Explicit cross-currency conversion via ExchangeRateBook (`testBaseCurrency` & `testAutomated`).
    let book = ExchangeRateBook::from_rates([
        ExchangeRate::new(eur, usd, 1.2042).unwrap(),
        ExchangeRate::new(eur, gbp, 0.6612).unwrap(),
    ])
    .unwrap();

    let m_gbp = gbp.amount(50_000.0);
    let m_eur = eur.amount(100_000.0);
    let m_usd = usd.amount(500_000.0);

    let in_eur = m_gbp
        .checked_mul(3.0)
        .unwrap()
        .add_in(&m_eur.checked_mul(2.5).unwrap(), eur, &book)
        .unwrap()
        .sub_in(&m_usd.checked_div_scalar(5.0).unwrap(), eur, &book)
        .unwrap()
        .add_in(
            &m_gbp
                .checked_mul(m_eur.ratio_via(&m_usd, &book).unwrap())
                .unwrap(),
            eur,
            &book,
        )
        .unwrap();
    let expected_eur = (50_000.0 / 0.6612) * 3.0 + 2.5 * 100_000.0 - (500_000.0 / 1.2042) / 5.0
        + (50_000.0 / 0.6612) * (100_000.0 / (500_000.0 / 1.2042));
    assert_eq!(in_eur.currency(), eur);
    assert!((in_eur.value() - expected_eur).abs() <= 1e-9);
    assert!((in_eur.rounded().value() - expected_eur).abs() < 0.01);

    let in_gbp = m_gbp
        .checked_mul(3.0)
        .unwrap()
        .add_in(&m_eur.checked_mul(2.5).unwrap(), gbp, &book)
        .unwrap()
        .sub_in(&m_usd.checked_div_scalar(5.0).unwrap(), gbp, &book)
        .unwrap()
        .add_in(
            &m_gbp
                .checked_mul(m_eur.ratio_via(&m_usd, &book).unwrap())
                .unwrap(),
            gbp,
            &book,
        )
        .unwrap();
    let expected_gbp = 50_000.0 * 3.0 + 2.5 * (100_000.0 * 0.6612)
        - (500_000.0 * 0.6612 / 1.2042) / 5.0
        + 50_000.0 * (100_000.0 / (500_000.0 / 1.2042));
    assert_eq!(in_gbp.currency(), gbp);
    assert!((in_gbp.value() - expected_gbp).abs() <= 1e-9);
}

#[test]
fn exchange_rate_book_multi_hop_bfs_triangulation_and_edge_cases() {
    let (eur, usd, gbp, chf, sek, jpy) = (
        Currency::EUR,
        Currency::USD,
        Currency::GBP,
        Currency::CHF,
        Currency::SEK,
        Currency::JPY,
    );

    // 5-rate chain from QuantLib `test-suite/exchangerate.cpp` (`testSmartLookup` Aug 4, 2004).
    let eur_usd = 1.1983;
    let gbp_eur = 1.0 / 0.6596;
    let usd_chf = 1.2847;
    let sek_chf = 0.1674;
    let sek_jpy = 14.5450;

    let book = ExchangeRateBook::from_rates([
        ExchangeRate::new(eur, usd, eur_usd).unwrap(),
        ExchangeRate::new(gbp, eur, gbp_eur).unwrap(),
        ExchangeRate::new(usd, chf, usd_chf).unwrap(),
        ExchangeRate::new(sek, chf, sek_chf).unwrap(),
        ExchangeRate::new(sek, jpy, sek_jpy).unwrap(),
    ])
    .unwrap();

    // Identity lookup
    let id = book.lookup(usd, usd).unwrap();
    assert_eq!(id.rate_type(), ExchangeRateType::Direct);
    assert_eq!(id.rate(), 1.0);

    // Direct lookup in both orientations
    let r_eur_gbp = book.lookup_direct(eur, gbp).unwrap();
    assert_eq!(r_eur_gbp.source(), eur);
    assert_eq!(r_eur_gbp.target(), gbp);
    assert!((r_eur_gbp.rate() - 0.6596).abs() <= 1e-15);

    // Direct-only lookup fails when triangulation is required
    assert!(matches!(
        book.lookup_with_type(gbp, jpy, ExchangeRateType::Direct),
        Err(CurrencyError::NoDirectRate { .. })
    ));

    // 2-hop: USD -> CHF -> SEK
    let usd_sek = book.lookup(usd, sek).unwrap();
    assert_eq!(usd_sek.rate_type(), ExchangeRateType::Derived);
    assert!((usd_sek.rate() - usd_chf / sek_chf).abs() <= 1e-12);

    // 5-hop: GBP -> EUR -> USD -> CHF -> SEK -> JPY and reverse JPY -> GBP
    let gbp_jpy = book.lookup(gbp, jpy).unwrap();
    assert_eq!(gbp_jpy.rate_type(), ExchangeRateType::Derived);
    assert!(gbp_jpy.chain_links().is_some());
    let expected_gbp_jpy = gbp_eur * eur_usd * usd_chf * sek_jpy / sek_chf;
    assert!((gbp_jpy.rate() - expected_gbp_jpy).abs() <= 1e-11);

    let m_gbp = gbp.amount(100_000.0);
    let conv_jpy = gbp_jpy.exchange(&m_gbp).unwrap();
    assert_eq!(conv_jpy.currency(), jpy);
    assert!((conv_jpy.value() - 100_000.0 * expected_gbp_jpy).abs() <= 1e-6);

    let jpy_gbp = book.lookup(jpy, gbp).unwrap();
    assert!((jpy_gbp.rate() - 1.0 / expected_gbp_jpy).abs() <= 1e-15);
    let back_gbp = jpy_gbp.exchange(&conv_jpy).unwrap();
    assert!((back_gbp.value() - 100_000.0).abs() <= 1e-9);

    // CNY vs CNH separation (both numeric code 156) + disconnected component check
    let cny_book =
        ExchangeRateBook::from_rates([ExchangeRate::new(usd, Currency::CNY, 7.1012).unwrap()])
            .unwrap();
    assert!(matches!(
        cny_book.lookup(usd, Currency::CNH),
        Err(CurrencyError::DisconnectedCurrencies { .. })
    ));

    // Shortest-path BFS determinism: 2-hop (AUD -> USD -> CAD) beats 3-hop (AUD -> EUR -> GBP -> CAD),
    // and equal-length diamond (AUD -> CHF -> NZD vs AUD -> USD -> NZD) breaks ties deterministically
    // by sorted ISO code (`CHF` < `USD`), independent of insertion order!
    let edges_order_a = [
        ExchangeRate::new(Currency::AUD, usd, 0.66).unwrap(),
        ExchangeRate::new(usd, Currency::CAD, 1.36).unwrap(),
        ExchangeRate::new(Currency::AUD, eur, 0.61).unwrap(),
        ExchangeRate::new(eur, gbp, 0.85).unwrap(),
        ExchangeRate::new(gbp, Currency::CAD, 1.74).unwrap(),
        ExchangeRate::new(usd, Currency::NZD, 1.65).unwrap(),
        ExchangeRate::new(Currency::AUD, chf, 0.59).unwrap(),
        ExchangeRate::new(chf, Currency::NZD, 1.85).unwrap(),
    ];
    let mut edges_order_b = edges_order_a.clone();
    edges_order_b.reverse();

    let book_a = ExchangeRateBook::from_rates(edges_order_a).unwrap();
    let book_b = ExchangeRateBook::from_rates(edges_order_b).unwrap();

    let aud_cad = book_a.lookup(Currency::AUD, Currency::CAD).unwrap();
    assert!((aud_cad.rate() - 0.66 * 1.36).abs() <= 1e-15);
    assert_eq!(
        aud_cad.rate(),
        book_b.lookup(Currency::AUD, Currency::CAD).unwrap().rate()
    );

    let aud_nzd_a = book_a.lookup(Currency::AUD, Currency::NZD).unwrap();
    let aud_nzd_b = book_b.lookup(Currency::AUD, Currency::NZD).unwrap();
    assert!((aud_nzd_a.rate() - 0.59 * 1.85).abs() <= 1e-15);
    assert_eq!(aud_nzd_a.rate(), aud_nzd_b.rate());

    // Invalid rate rejections
    assert_eq!(
        ExchangeRate::new(eur, usd, 0.0),
        Err(CurrencyError::InvalidRate)
    );
    assert_eq!(
        ExchangeRate::new(eur, usd, -1.1),
        Err(CurrencyError::InvalidRate)
    );
    assert!(matches!(
        ExchangeRateBook::from_rates([ExchangeRate::<f64>::identity(usd)]),
        Err(CurrencyError::SameCurrency(_))
    ));
}

#[test]
fn dual2_cross_rate_triangulation_gradients_and_hessians_match_central_fd() {
    // 3-leg chain: GBP -> EUR -> USD -> JPY where:
    //   q0 = EUR/GBP (inverted), q1 = EUR/USD (multiplied), q2 = JPY/USD (inverted)
    // So cross rate GBP/JPY(q0, q1, q2) = q1 / (q0 * q2).
    let q = [0.8540_f64, 1.0860_f64, 0.00645_f64];
    let amount_gbp = 250_000.0;

    let eval_f64 = |p: [f64; 3]| -> f64 {
        let book = ExchangeRateBook::from_rates([
            ExchangeRate::new(Currency::EUR, Currency::GBP, p[0]).unwrap(),
            ExchangeRate::new(Currency::EUR, Currency::USD, p[1]).unwrap(),
            ExchangeRate::new(Currency::JPY, Currency::USD, p[2]).unwrap(),
        ])
        .unwrap();
        Currency::GBP
            .amount(amount_gbp)
            .convert_to(Currency::JPY, &book)
            .unwrap()
            .value()
    };

    let book_ad = ExchangeRateBook::from_rates([
        ExchangeRate::new(Currency::EUR, Currency::GBP, Dual2::<3>::variable(q[0], 0)).unwrap(),
        ExchangeRate::new(Currency::EUR, Currency::USD, Dual2::<3>::variable(q[1], 1)).unwrap(),
        ExchangeRate::new(Currency::JPY, Currency::USD, Dual2::<3>::variable(q[2], 2)).unwrap(),
    ])
    .unwrap();
    let converted = Currency::GBP
        .amount(Dual2::<3>::from_value(amount_gbp))
        .convert_to(Currency::JPY, &book_ad)
        .unwrap()
        .value();

    let v = converted.val;
    assert!((v - eval_f64(q)).abs() <= 1e-9);
    // Exact analytical 2nd derivatives of V(q0, q1, q2) = amount_gbp * q1 / (q0 * q2):
    assert!((converted.d2[0][0] - 2.0 * v / (q[0] * q[0])).abs() <= 1e-7);
    assert!(converted.d2[1][1].abs() <= 1e-15);
    assert!((converted.d2[2][2] - 2.0 * v / (q[2] * q[2])).abs() <= 1e-4);

    for i in 0..3 {
        let hi = 1e-4 * q[i];
        let mut up = q;
        let mut dn = q;
        up[i] += hi;
        dn[i] -= hi;
        let fd_grad = (eval_f64(up) - eval_f64(dn)) / (2.0 * hi);
        let rel_g = (converted.d1[i] - fd_grad).abs() / fd_grad.abs().max(1.0);
        assert!(
            rel_g < 1e-7,
            "grad[{i}] AD={} vs FD={fd_grad}",
            converted.d1[i]
        );

        let fd_diag = (eval_f64(up) - 2.0 * v + eval_f64(dn)) / (hi * hi);
        let scale_diag = fd_diag.abs().max(v / (q[i] * q[i]));
        assert!(
            (converted.d2[i][i] - fd_diag).abs() <= 1e-6 * scale_diag,
            "hess[{i}][{i}] AD={} vs FD={fd_diag}",
            converted.d2[i][i]
        );

        for j in (i + 1)..3 {
            let hj = 1e-4 * q[j];
            let (mut pp, mut pm, mut mp, mut mm) = (q, q, q, q);
            pp[i] += hi;
            pp[j] += hj;
            pm[i] += hi;
            pm[j] -= hj;
            mp[i] -= hi;
            mp[j] += hj;
            mm[i] -= hi;
            mm[j] -= hj;
            let fd_cross =
                (eval_f64(pp) - eval_f64(pm) - eval_f64(mp) + eval_f64(mm)) / (4.0 * hi * hj);
            assert!((converted.d2[i][j] - converted.d2[j][i]).abs() <= 1e-9);
            let scale_cross = fd_cross.abs().max(v / (q[i] * q[j]));
            assert!(
                (converted.d2[i][j] - fd_cross).abs() <= 1e-6 * scale_cross,
                "hess[{i}][{j}] AD={} vs FD={fd_cross}",
                converted.d2[i][j]
            );
        }
    }
}

#[test]
fn inverse_chain_retains_representable_rate_when_direct_product_overflows() {
    let a = ExchangeRate::new(Currency::USD, Currency::EUR, 1e155).unwrap();
    let b = ExchangeRate::new(Currency::JPY, Currency::USD, 1e155).unwrap();
    let c = ExchangeRate::chain(&a, &b).unwrap();
    assert_eq!((c.source(), c.target()), (Currency::EUR, Currency::JPY));
    assert_eq!(c.rate(), 1e-310);
    let amount = c.exchange(&Currency::EUR.amount(1e300)).unwrap();
    assert!((amount.value() / 1e-10 - 1.).abs() < 5e-14);
}
