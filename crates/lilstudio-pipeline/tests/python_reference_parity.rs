//! Живий паритет із референсом `liltts-service` / HF Space на 90 різноманітних текстах.
//!
//! Golden-фікстуру знято з Python (`lilnormalizer` → `lilstressor` →
//! `liltts.ukrainian.normalize` → `liltts.text.phonemize(auto_stress=False)`).
//! У рантаймі LilStudio не потребує Python: тест лише звіряє результат Rust-пайплайну
//! зі збереженим еталоном. Запуск із реальними моделями:
//!   LILSTUDIO_NORMALIZER_DIR=... LILSTUDIO_STRESSOR_DIR=... cargo test -p lilstudio-pipeline --test python_reference_parity

use serde::Deserialize;

#[derive(Debug, Deserialize)]
struct SentenceRef {
    norm: String,
    syms: Vec<String>,
    ids: Vec<i64>,
    stress: Vec<i64>,
}

#[derive(Debug, Deserialize)]
struct CaseRef {
    input: String,
    verbalized: String,
    stressed: String,
    sentences: Vec<SentenceRef>,
}

fn cases() -> Vec<CaseRef> {
    serde_json::from_str(include_str!("fixtures/python_reference_parity.json")).unwrap()
}

#[test]
fn matches_python_reference_on_90_cases() {
    let Ok(norm_dir) = std::env::var("LILSTUDIO_NORMALIZER_DIR") else {
        eprintln!("skip: LILSTUDIO_NORMALIZER_DIR not set");
        return;
    };
    let Ok(stressor_dir) = std::env::var("LILSTUDIO_STRESSOR_DIR") else {
        eprintln!("skip: LILSTUDIO_STRESSOR_DIR not set");
        return;
    };
    let normalizer = lilstudio_normalizer::OnnxNormalizer::open(&norm_dir, 1).unwrap();
    let stressor = lilstudio_stress::OnnxStressor::open(&stressor_dir, 1).unwrap();
    let split = fancy_regex::Regex::new(r"(?<=[.!?…])\s+").unwrap();

    let mut mismatches = 0;
    for case in &cases() {
        let verbalized = normalizer.normalize(&case.input).unwrap();
        let stressed = lilstudio_stress::stress_text(&verbalized, Some(&stressor), None).unwrap();
        if verbalized != case.verbalized || stressed != case.stressed {
            eprintln!(
                "MISMATCH `{}`:\n  verbalized: got {verbalized:?}, ref {:?}\n  stressed:   got {stressed:?}, ref {:?}",
                case.input, case.verbalized, case.stressed
            );
            mismatches += 1;
            continue;
        }
        let mut sentences: Vec<&str> = split
            .split(&stressed)
            .map(|s| s.unwrap().trim())
            .filter(|s| !s.is_empty())
            .collect();
        if sentences.len() != case.sentences.len() {
            eprintln!("sentence count mismatch on `{}`", case.input);
            mismatches += 1;
            continue;
        }
        for (sent, expected) in sentences.drain(..).zip(&case.sentences) {
            let norm = lilstudio_text::normalize::normalize(sent);
            let got = lilstudio_text::g2p::phonemize(
                &norm,
                None::<&fn(&str) -> Option<String>>,
            );
            let (syms, ids, stress) = match got {
                Ok(p) => (p.symbols, p.ids, p.stress),
                // Python кидає UnreadableText для речень без вимовних символів.
                Err(_) => (Vec::new(), Vec::new(), Vec::new()),
            };
            if norm != expected.norm
                || syms != expected.syms
                || ids != expected.ids
                || stress != expected.stress
            {
                eprintln!(
                    "PHONEME MISMATCH on `{}` / `{}`:\n  got: syms={syms:?} ids={ids:?}\n  ref: syms={:?} ids={:?}",
                    case.input, sent, expected.syms, expected.ids
                );
                mismatches += 1;
                break;
            }
        }
    }
    assert_eq!(mismatches, 0, "{mismatches} parity mismatches out of {} cases", cases().len());
}
