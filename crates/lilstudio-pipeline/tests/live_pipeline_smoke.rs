//! Живий smoke для end-to-end пайплайна LilStudio (реальні ONNX-моделі).
//!
//! Запуск на сервері:
//!   LILSTUDIO_TTS_DIR=/root/liltts-service/models/liltts \
//!   LILSTUDIO_NORMALIZER_DIR=/root/liltts-service/models/lilnormalizer-uk/onnx \
//!   LILSTUDIO_STRESSOR_DIR=/root/liltts-service/models/lilstressor-uk \
//!   LILSTUDIO_STRESS_TRIE=/root/liltts-service/.venv/lib/python3.13/site-packages/ukrainian_word_stress/data/stress.trie \
//!   cargo test -p lilstudio-pipeline --test live_pipeline_smoke -- --nocapture

use lilstudio_pipeline::{Pipeline, SynthOptions};

#[test]
fn synth_smoke() {
    let Ok(tts_dir) = std::env::var("LILSTUDIO_TTS_DIR") else {
        eprintln!("skip: LILSTUDIO_TTS_DIR not set");
        return;
    };
    let norm = std::env::var("LILSTUDIO_NORMALIZER_DIR").ok();
    let stressor = std::env::var("LILSTUDIO_STRESSOR_DIR").ok();
    let trie = std::env::var("LILSTUDIO_STRESS_TRIE").ok();

    let p = Pipeline::open(
        &tts_dir,
        norm.as_deref(),
        stressor.as_deref(),
        trie.as_deref(),
        2,
    )
    .unwrap();

    let mut opts = SynthOptions::default();
    opts.voice = "Boyd".into();
    let wav = p
        .synthesize_wav(
            "Привіт! Сьогодні 12.05.2026, вартість 21 гривня. Замок на горі і замок на дверях. [speed=0.8]Повільніше.[/speed]",
            &opts,
        )
        .unwrap();
    assert!(wav.len() > 44, "wav too small");
    assert_eq!(&wav[0..4], b"RIFF");
    assert_eq!(&wav[8..12], b"WAVE");
    // 24kHz mono PCM16 => bytes per second = 48000, expect > 2 seconds
    let pcm_bytes = wav.len() - 44;
    let seconds = pcm_bytes as f32 / 48000.0;
    eprintln!("wav bytes={} pcm_seconds={seconds:.2}", wav.len());
    assert!(seconds > 2.0, "audio too short: {seconds}s");
}
