//! Жива перевірка з реальним `lilnormalizer-uk` v11.
//! Запуск:
//!   LILNORMALIZER_DIR=/root/liltts-service/models/lilnormalizer-uk \
//!   cargo test -p lilstudio-normalizer --test live_norm_parity -- --nocapture

use serde::Deserialize;

#[derive(Debug, Deserialize)]
struct Case {
    text: String,
    normalized: String,
}

#[test]
fn normalizer_matches_reference() {
    let Ok(dir) = std::env::var("LILNORMALIZER_DIR") else {
        eprintln!("skip: LILNORMALIZER_DIR not set");
        return;
    };
    let norm = lilstudio_normalizer::OnnxNormalizer::open(&dir, 1).unwrap();
    let cases: Vec<Case> = serde_json::from_str(include_str!("fixtures/norm_parity.json")).unwrap();
    let mut mismatches = 0;
    for case in &cases {
        let got = norm.normalize(&case.text).unwrap();
        if got != case.normalized {
            eprintln!("MISMATCH\n  in:  {:?}\n  got: {:?}\n  exp: {:?}", case.text, got, case.normalized);
            mismatches += 1;
        } else {
            eprintln!("OK: {:?}", case.text);
        }
    }
    assert_eq!(mismatches, 0, "{mismatches} normalizer mismatches");
}
