//! Порівняльний тест із еталонним фронтендом `liltts` (Python, Apache-2.0).
//! Фікстури згенеровано на сервері з `liltts.ukrainian.normalize/stress_text`
//! та `liltts.text.phonemize(auto_stress=False)`.

use serde::Deserialize;

#[derive(Debug, Deserialize)]
struct Case {
    text: String,
    normalized: String,
    stressed: String,
    symbols: Vec<String>,
    ids: Vec<i64>,
    stress: Vec<i64>,
}

#[test]
fn parity_with_reference_liltts_frontend() {
    let raw = include_str!("fixtures/parity.json");
    let cases: Vec<Case> = serde_json::from_str(raw).unwrap();
    assert_eq!(cases.len(), 15);
    let mut mismatches = 0;
    for case in &cases {
        let norm = lilstudio_text::normalize(&case.text);
        let ph = lilstudio_text::g2p::phonemize(&case.stressed, None::<&fn(&str) -> Option<String>>);
        let ph = match ph {
            Ok(p) => p,
            Err(e) => {
                eprintln!("ERROR on `{}`: {e:#}", case.text);
                mismatches += 1;
                continue;
            }
        };
        if norm != case.normalized {
            eprintln!("NORMALIZE mismatch on `{}`:\n  got:      {norm:?}\n  expected: {:?}", case.text, case.normalized);
            mismatches += 1;
        }
        if ph.symbols != case.symbols || ph.ids != case.ids || ph.stress != case.stress {
            eprintln!("PHONEMES mismatch on `{}` (stressed {:?}):\n  got:      {:?}\n  expected: {:?}",
                case.text, case.stressed, ph.symbols, case.symbols);
            if ph.ids != case.ids {
                eprintln!("  ids got:      {:?}\n  ids expected: {:?}", ph.ids, case.ids);
            }
            if ph.stress != case.stress {
                eprintln!("  stress got:      {:?}\n  stress expected: {:?}", ph.stress, case.stress);
            }
            mismatches += 1;
        }
    }
    assert_eq!(mismatches, 0, "{mismatches} parity mismatches out of {} cases", cases.len());
}
