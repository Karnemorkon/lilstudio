//! Smoke-тест із реальним `model.onnx` (виконується лише за наявності `LILSTUDIO_MODEL_DIR`).
//!
//! Приклад:
//! `LILSTUDIO_MODEL_DIR=/root/liltts-service/models/liltts cargo test -p lilstudio-infer --test live_onnx_smoke -- --nocapture`

use std::path::PathBuf;

use lilstudio_infer::{LilttsInferencer, SpeedSpec, StyleMix, SynthRequest};
use serde::Deserialize;

#[derive(Debug, Deserialize)]
struct PhonemeFixture {
    text: String,
    tokens: Vec<i64>,
    stress: Vec<i64>,
}

fn fixtures() -> Vec<PhonemeFixture> {
    let raw = include_str!("fixtures/phonemes.json");
    serde_json::from_str(raw).expect("parse phonemes fixture")
}

#[test]
fn live_onnx_contract_and_determinism() {
    let Ok(dir) = std::env::var("LILSTUDIO_MODEL_DIR") else {
        eprintln!("skip: set LILSTUDIO_MODEL_DIR to run live ONNX smoke");
        return;
    };
    let infer = LilttsInferencer::open(PathBuf::from(dir), 4).expect("open liltts model");
    let styles = StyleMix::parse("sarcastic:0.8,laughing:0.5", &infer.meta).unwrap();
    let cases = fixtures();

    for (i, case) in cases.iter().enumerate() {
        let req = SynthRequest {
            tokens: case.tokens.clone(),
            stress: case.stress.clone(),
            voice: "Siren".into(),
            speed: SpeedSpec::PerToken(vec![1.0; case.tokens.len()]),
            style: styles.clone(),
            style_strength: 1.0,
            ..Default::default()
        };
        let out = infer.synthesize(&req).unwrap_or_else(|e| {
            panic!("synthesize #{} (`{}`) failed: {e:#}", i, case.text)
        });
        assert!(!out.audio.is_empty(), "empty audio for `{}`", case.text);
        assert!(
            out.audio.iter().all(|s| s.is_finite()),
            "non-finite samples for `{}`",
            case.text
        );
        let peak = out.audio.iter().map(|s| s.abs()).fold(0.0f32, f32::max);
        assert!(peak > 0.001, "silent audio for `{}`", case.text);
        let again = infer.synthesize(&req).unwrap();
        assert_eq!(
            out.audio, again.audio,
            "ONNX graph must be deterministic for identical inputs"
        );
        let dur_s = out.audio.len() as f64 / infer.meta.sample_rate as f64;
        println!(
            "#{} dur={:.3}s peak={:.3} tokens={} frames={:?}",
            i,
            dur_s,
            peak,
            case.tokens.len(),
            out.durations
        );
    }

    // Переконатись, що інший голос/швидкість змінюють вихід (контракт реально працює).
    let case = &cases[0];
    let base = infer
        .synthesize(&SynthRequest {
            tokens: case.tokens.clone(),
            stress: case.stress.clone(),
            voice: "Boyd".into(),
            ..Default::default()
        })
        .unwrap();
    let faster = infer
        .synthesize(&SynthRequest {
            tokens: case.tokens.clone(),
            stress: case.stress.clone(),
            voice: "Boyd".into(),
            speed: SpeedSpec::PerToken(vec![0.7; case.tokens.len()]),
            ..Default::default()
        })
        .unwrap();
    assert_ne!(base.audio.len(), faster.audio.len(), "speed must change duration");
    println!(
        "voice=Boyd base={} samples, speed=0.7 -> {} samples",
        base.audio.len(),
        faster.audio.len()
    );
}
