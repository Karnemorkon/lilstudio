//! Back-ASR PoC для QC українського синтезу LilStudio.
//!
//! Цільовий бекенд — **`sherpa-onnx`** (feature `sherpa`, вимкнений за замовчуванням),
//! бо він підтримує офлайн українські CTC/Transducer моделі без Python у рантаймі.
//! `TinyASR` розглядається лише після PoC, якщо `sherpa-onnx` не проходить критерії
//! (WER/CER, RAM/RTF, ліцензія ваг, стабільність інтеграції).

use anyhow::{bail, Result};
use serde::Serialize;

/// Вимірювання одного прогону розпізнавання.
#[derive(Debug, Clone, Serialize)]
pub struct AsrResult {
    pub text: String,
    pub audio_seconds: f64,
    pub elapsed_seconds: f64,
    pub rtf: f64,
}

/// Нормалізація для метрик: нижній регістр, єдина апострофна риска,
/// вилучення пунктуації (CTC-моделі друкують нижній регістр без пунктуації).
pub fn normalize_for_metrics(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        match ch {
            '\'' | '\u{2019}' => out.push('\''),
            c if c.is_alphanumeric() || c == '\'' || c.is_whitespace() => {
                for lc in c.to_lowercase() {
                    out.push(lc);
                }
            }
            _ => out.push(' '),
        }
    }
    out.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Character Error Rate (редакційна відстань на символах, 0..=1).
pub fn cer(reference: &str, hypothesis: &str) -> f64 {
    let a: Vec<char> = normalize_for_metrics(reference).chars().collect();
    let b: Vec<char> = normalize_for_metrics(hypothesis).chars().collect();
    edit_rate(&a, &b)
}

/// Word Error Rate (редакційна відстань на словах, 0..=1).
pub fn wer(reference: &str, hypothesis: &str) -> f64 {
    let a = normalize_for_metrics(reference);
    let b = normalize_for_metrics(hypothesis);
    let aw: Vec<&str> = a.split(' ').collect();
    let bw: Vec<&str> = b.split(' ').collect();
    edit_rate(&aw, &bw)
}

fn edit_rate<T: PartialEq + Clone>(a: &[T], b: &[T]) -> f64 {
    if a.is_empty() {
        return if b.is_empty() { 0.0 } else { 1.0 };
    }
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    for (i, x) in a.iter().enumerate() {
        let mut cur = vec![i + 1];
        for (j, y) in b.iter().enumerate() {
            let cost = if x == y { 0 } else { 1 };
            cur.push((prev[j + 1] + 1).min(cur[j] + 1).min(prev[j] + cost));
        }
        prev = cur;
    }
    prev[b.len()] as f64 / a.len() as f64
}

/// Читає mono PCM16 WAV у `f32` у діапазоні [-1, 1].
pub fn read_pcm16_wav(path: impl AsRef<std::path::Path>) -> Result<(Vec<f32>, i32)> {
    let mut reader = hound::WavReader::open(path.as_ref())?;
    let spec = reader.spec();
    if spec.channels != 1 || spec.sample_format != hound::SampleFormat::Int || spec.bits_per_sample != 16 {
        bail!(
            "expected mono PCM16 WAV, got {}ch {:?} {}bit",
            spec.channels,
            spec.sample_format,
            spec.bits_per_sample
        );
    }
    let samples = reader
        .samples::<i16>()
        .map(|s| s.map(|v| v as f32 / 32768.0))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    Ok((samples, spec.sample_rate as i32))
}

/// Зведений звіт PoC по набору тестових реплік.
#[derive(Debug, Clone, Default, Serialize)]
pub struct AsrReport {
    pub model: String,
    pub license: String,
    pub model_size_mb: f64,
    pub cases: usize,
    pub mean_cer: f64,
    pub mean_wer: f64,
    pub rtf: f64,
    pub audio_seconds: f64,
    pub elapsed_seconds: f64,
    pub peak_rss_mb: Option<f64>,
}

impl AsrReport {
    pub fn from_results(
        model: impl Into<String>,
        license: impl Into<String>,
        model_size_mb: f64,
        pairs: &[(String, AsrResult)],
        peak_rss_mb: Option<f64>,
    ) -> Self {
        let cases = pairs.len().max(1) as f64;
        let audio_seconds: f64 = pairs.iter().map(|(_, r)| r.audio_seconds).sum();
        let elapsed_seconds: f64 = pairs.iter().map(|(_, r)| r.elapsed_seconds).sum();
        Self {
            model: model.into(),
            license: license.into(),
            model_size_mb,
            cases: pairs.len(),
            mean_cer: pairs.iter().map(|(r, h)| cer(r, &h.text)).sum::<f64>() / cases,
            mean_wer: pairs.iter().map(|(r, h)| wer(r, &h.text)).sum::<f64>() / cases,
            rtf: if audio_seconds > 0.0 { elapsed_seconds / audio_seconds } else { 0.0 },
            audio_seconds,
            elapsed_seconds,
            peak_rss_mb,
        }
    }
}

#[cfg(feature = "sherpa")]
pub mod sherpa;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metrics_ignore_case_and_punctuation() {
        assert_eq!(cer("Привіт, світе!", "привіт світе"), 0.0);
        assert_eq!(wer("Замок на горі", "замок на горі"), 0.0);
        assert!((wer("замок на горі", "замок на дверях") - 1.0 / 3.0).abs() < 1e-9);
        assert_eq!(edit_rate(&[] as &[char], &[] as &[char]), 0.0);
    }
}
