//! Контракт `model.json` моделі `liltts` (єдине джерело істини для інференсу).

use std::path::Path;

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};

pub const EXPECTED_INPUTS: &[&str] = &[
    "tokens",
    "stress",
    "voice",
    "speed",
    "pitch_shift",
    "pitch_range",
    "style",
    "style_strength",
    "style_weights",
];
pub const EXPECTED_OUTPUTS: &[&str] = &["audio", "durations"];

/// Очікуваний відбиток фронтенду `liltts-19-voices-emotional-tts`.
/// Якщо `model.json` має інший fingerprint, tokенізатор має бути перевірено/адаптовано.
pub const EXPECTED_FRONTEND_FINGERPRINT: &str =
    "329a4ba0f66126f2f670b11c5da1e8a9d40589bb47d7dff99c4b2b51d43ab8f9";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LilttsMeta {
    pub sample_rate: u32,
    pub hop: u32,
    pub voices: Vec<String>,
    pub styles: Vec<String>,
    pub symbols: Vec<String>,
    pub max_tokens: usize,
    pub max_frames: usize,
    pub step: Option<u64>,
    pub frontend: Option<String>,
    pub frontend_fingerprint: Option<String>,
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
    pub speed_per_symbol: bool,
}

impl LilttsMeta {
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let raw = std::fs::read_to_string(path)
            .with_context(|| format!("read model.json {}", path.display()))?;
        let meta: Self = serde_json::from_str(&raw)
            .with_context(|| format!("parse model.json {}", path.display()))?;
        meta.validate()
            .with_context(|| format!("validate model.json {}", path.display()))?;
        Ok(meta)
    }

    pub fn validate(&self) -> Result<()> {
        if self.sample_rate != 24_000 {
            bail!("unexpected sample_rate={} (expected 24000)", self.sample_rate);
        }
        if self.hop != 256 {
            bail!("unexpected hop={} (expected 256)", self.hop);
        }
        if self.voices.len() != 19 {
            bail!("expected 19 voices, got {}", self.voices.len());
        }
        if self.styles.len() != 12 {
            bail!("expected 12 styles, got {}", self.styles.len());
        }
        if self.symbols.len() < 100 {
            bail!("symbols list looks truncated ({} entries)", self.symbols.len());
        }
        for expected in EXPECTED_INPUTS {
            if !self.inputs.iter().any(|i| i == expected) {
                bail!("model.json missing required input `{expected}`");
            }
        }
        for expected in EXPECTED_OUTPUTS {
            if !self.outputs.iter().any(|o| o == expected) {
                bail!("model.json missing required output `{expected}`");
            }
        }
        if self.max_tokens == 0 || self.max_frames == 0 {
            bail!("max_tokens/max_frames must be positive");
        }
        if let Some(fp) = &self.frontend_fingerprint {
            if fp != EXPECTED_FRONTEND_FINGERPRINT {
                tracing::warn!(
                    expected = EXPECTED_FRONTEND_FINGERPRINT,
                    actual = %fp,
                    "model.json frontend_fingerprint differs from reference liltts frontend; \
                     verify tokenization parity"
                );
            }
        }
        Ok(())
    }

    /// Індекс голосу у вході `voice`.
    pub fn voice_index(&self, voice: &str) -> Option<usize> {
        self.voices.iter().position(|v| v == voice)
    }

    /// Індекс емоції у масиві `styles` (0..11).
    /// У тензорі `style_weights` перший елемент — нейтральна (індекс 0),
    /// а стилі зміщені на +1 (див. `style_weights_len`).
    pub fn style_index(&self, style: &str) -> Option<usize> {
        self.styles.iter().position(|s| s == style)
    }

    /// Фактична довжина `style_weights`: `[neutral, styles[0..12]]` = 13.
    pub fn style_weights_len(&self) -> usize {
        self.styles.len() + 1
    }

    /// Індекс у `model.json::symbols`.
    pub fn symbol_index(&self, symbol: &str) -> Option<usize> {
        self.symbols.iter().position(|s| s == symbol)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> LilttsMeta {
        LilttsMeta::from_file(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/model.json"
        ))
        .unwrap()
    }

    #[test]
    fn reference_contract() {
        let meta = fixture();
        assert_eq!(meta.sample_rate, 24000);
        assert_eq!(meta.hop, 256);
        assert_eq!(meta.max_tokens, 512);
        assert_eq!(meta.max_frames, 3000);
        assert!(meta.speed_per_symbol);
        assert_eq!(meta.voices.len(), 19);
        assert_eq!(meta.styles.len(), 12);
        assert_eq!(meta.style_weights_len(), 13);
        assert_eq!(meta.voice_index("Boyd"), Some(1));
        assert_eq!(meta.style_index("angry"), Some(1));
        assert_eq!(meta.symbol_index("<pad>"), Some(0));
        assert_eq!(
            meta.frontend_fingerprint.as_deref(),
            Some(EXPECTED_FRONTEND_FINGERPRINT)
        );
    }

    #[test]
    fn rejects_bad_sample_rate() {
        let mut meta = fixture();
        meta.sample_rate = 16000;
        assert!(meta.validate().is_err());
    }
}
