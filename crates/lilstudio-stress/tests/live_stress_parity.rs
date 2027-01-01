//! Жива перевірка порівняння з еталонним Python `lilstressor` та `stress.trie`.
//! Запуск на сервері з models:
//!   LILSTRESSOR_DIR=/root/liltts-service/models/lilstressor-uk \
//!   LILSTRESS_TRIE=/root/liltts-service/.venv/lib/python3.13/site-packages/ukrainian_word_stress/data/stress.trie \
//!   cargo test -p lilstudio-stress --test live_stress_parity -- --nocapture

use serde::Deserialize;

#[derive(Debug, Deserialize)]
struct Case {
    text: String,
    onnx: String,
    trie: String,
}

fn cases() -> Vec<Case> {
    serde_json::from_str(include_str!("fixtures/stress_parity.json")).unwrap()
}

#[test]
fn onnx_matches_reference() {
    let Ok(dir) = std::env::var("LILSTRESSOR_DIR") else {
        eprintln!("skip: LILSTRESSOR_DIR not set");
        return;
    };
    let stressor = lilstudio_stress::OnnxStressor::open(&dir, 1).unwrap();
    let mut mismatches = 0;
    for case in &cases() {
        let got = stressor.stress_text(&case.text).unwrap();
        if got != case.onnx {
            eprintln!("ONNX mismatch on `{}`:\n  got:      {got:?}\n  expected: {:?}", case.text, case.onnx);
            mismatches += 1;
        }
    }
    assert_eq!(mismatches, 0, "{mismatches} ONNX stress mismatches");
}

#[test]
fn trie_matches_reference() {
    let Ok(path) = std::env::var("LILSTRESS_TRIE") else {
        eprintln!("skip: LILSTRESS_TRIE not set");
        return;
    };
    let trie = lilstudio_stress::StressTrie::open(&path).unwrap();
    let mut mismatches = 0;
    for case in &cases() {
        let got = trie.apply(&case.text);
        let expected = case.trie.replace('\u{00b4}', "\u{0301}");
        if got != expected {
            eprintln!("TRIE mismatch on `{}`:\n  got:      {got:?}\n  expected: {expected:?}", case.text);
            mismatches += 1;
        }
    }
    assert_eq!(mismatches, 0, "{mismatches} trie stress mismatches");
}
