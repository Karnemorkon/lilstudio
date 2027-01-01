//! Офлайн Back-ASR на `sherpa-onnx` (.feature `sherpa`).
//!
//! Підтримувані українські моделі (вибір за `model_type`):
//! - `nemo_ctc` — напр. `ElectroUndead/sherpa-onnx-gigaam-ukrainian-ctc-int8` (MIT),
//!   `mults/mova-asr-uk-citrinet512-int8` (BSD-3-Clause);
//! - `moonshine` — `sherpa-onnx-moonshine-base-uk-quantized-2026-02-27`
//!   (Moonshine AI Community License, **некомерційна** — лише для порівняння в PoC).

use std::path::Path;
use std::time::Instant;

use anyhow::{bail, Context, Result};
use serde::Serialize;
use sherpa_onnx::{
    OfflineModelConfig, OfflineNemoEncDecCtcModelConfig, OfflineRecognizer,
    OfflineRecognizerConfig,
};

use crate::AsrResult;

/// Опис завантаженої моделі для звіту PoC.
#[derive(Debug, Clone, Serialize)]
pub struct ModelCard {
    pub name: String,
    pub license: String,
    pub model_type: String,
    pub size_mb: f64,
}

/// Офлайн-розпізнавач `sherpa-onnx`.
pub struct SherpaAsr {
    recognizer: OfflineRecognizer,
    pub card: ModelCard,
}

impl SherpaAsr {
    /// Завантажити `nemo_ctc` модель (`model.int8.onnx` + `tokens.txt`).
    pub fn open_nemo_ctc(dir: impl AsRef<Path>, name: &str, license: &str, threads: i32) -> Result<Self> {
        let dir = dir.as_ref();
        let model = dir.join("model.int8.onnx");
        let tokens = dir.join("tokens.txt");
        for p in [&model, &tokens] {
            if !p.exists() {
                bail!("missing ASR file {}", p.display());
            }
        }
        let mut config = OfflineRecognizerConfig::default();
        config.model_config = OfflineModelConfig {
            nemo_ctc: OfflineNemoEncDecCtcModelConfig {
                model: Some(model.display().to_string()),
            },
            tokens: Some(tokens.display().to_string()),
            num_threads: threads,
            provider: Some("cpu".into()),
            model_type: Some("nemo_ctc".into()),
            ..Default::default()
        };
        let recognizer = OfflineRecognizer::create(&config)
            .context("create sherpa-onnx OfflineRecognizer (nemo_ctc)")?;
        let size_mb = std::fs::metadata(&model)?.len() as f64 / (1024.0 * 1024.0);
        Ok(Self {
            recognizer,
            card: ModelCard {
                name: name.into(),
                license: license.into(),
                model_type: "nemo_ctc".into(),
                size_mb,
            },
        })
    }

    /// Розпізнати вже декодований mono PCM16 сигнал у `[-1, 1]`.
    pub fn transcribe_samples(&self, samples: &[f32], sample_rate: i32) -> AsrResult {
        let audio_seconds = samples.len() as f64 / sample_rate.max(1) as f64;
        let start = Instant::now();
        let stream = self.recognizer.create_stream();
        stream.accept_waveform(sample_rate, samples);
        self.recognizer.decode(&stream);
        let text = stream
            .get_result()
            .map(|r| r.text.trim().to_string())
            .unwrap_or_default();
        let elapsed_seconds = start.elapsed().as_secs_f64();
        AsrResult {
            text,
            audio_seconds,
            elapsed_seconds,
            rtf: if audio_seconds > 0.0 { elapsed_seconds / audio_seconds } else { 0.0 },
        }
    }

    /// Розпізнати mono PCM16 WAV-файл (24 кГц або 16 кГц).
    pub fn transcribe_wav(&self, path: impl AsRef<Path>) -> Result<AsrResult> {
        let (samples, sample_rate) = crate::read_pcm16_wav(path)?;
        Ok(self.transcribe_samples(&samples, sample_rate))
    }
}
