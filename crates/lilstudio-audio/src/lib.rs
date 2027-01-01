//! Аудіо-утиліти LilStudio: WAV, PCM16, тиша, нормалізація піку.

use anyhow::{bail, Result};

pub const SAMPLE_RATE: u32 = 24_000;
pub const CHANNELS: u16 = 1;
pub const BITS_PER_SAMPLE: u16 = 16;

/// Лінійний float32 [-1,1] -> PCM16 LE bytes.
pub fn pcm16_bytes(samples: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(samples.len() * 2);
    for &s in samples {
        let v = (s.clamp(-1.0, 1.0) * 32767.0) as i16;
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

/// Повний WAV (RIFF/WAVE, fmt + data), mono PCM16.
pub fn wav_bytes(samples: &[f32], sample_rate: u32) -> Vec<u8> {
    let pcm = pcm16_bytes(samples);
    let data_len = pcm.len() as u32;
    let byte_rate = sample_rate * (CHANNELS as u32) * (BITS_PER_SAMPLE as u32) / 8;
    let block_align = CHANNELS * (BITS_PER_SAMPLE / 8);
    let mut out = Vec::with_capacity(44 + pcm.len());
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data_len).to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes()); // PCM fmt chunk size
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM format
    out.extend_from_slice(&CHANNELS.to_le_bytes());
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&block_align.to_le_bytes());
    out.extend_from_slice(&BITS_PER_SAMPLE.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    out.extend_from_slice(&pcm);
    out
}

/// Заголовок для streaming WAV (data chunk size = 0xFFFFFFFF).
pub fn streaming_wav_header(sample_rate: u32) -> Vec<u8> {
    let byte_rate = sample_rate * (CHANNELS as u32) * (BITS_PER_SAMPLE as u32) / 8;
    let block_align = CHANNELS * (BITS_PER_SAMPLE / 8);
    let mut out = Vec::with_capacity(44);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&CHANNELS.to_le_bytes());
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&block_align.to_le_bytes());
    out.extend_from_slice(&BITS_PER_SAMPLE.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
    out
}

/// Тиша заданої тривалості.
pub fn silence(duration_ms: u32, sample_rate: u32) -> Vec<f32> {
    let n = (sample_rate as u64 * duration_ms as u64 / 1000) as usize;
    vec![0.0; n]
}

/// Нормалізувати пік до `target_peak` (як у референсі: 0.99).
pub fn normalize_peak(audio: &mut [f32], target_peak: f32) {
    if !(target_peak.is_finite() && target_peak > 0.0) {
        return;
    }
    let peak = audio
        .iter()
        .fold(0.0f32, |m, &s| m.max(s.abs()));
    if peak > target_peak && peak > 0.0 {
        let scale = target_peak / peak;
        for s in audio {
            *s *= scale;
        }
    }
}

/// Сконкатенувати шматки з паузою між ними.
pub fn join_with_silence(chunks: &[Vec<f32>], silence_ms: u32, sample_rate: u32) -> Vec<f32> {
    if chunks.is_empty() {
        return Vec::new();
    }
    let gap = silence(silence_ms, sample_rate);
    let total: usize = chunks.iter().map(|c| c.len()).sum::<usize>()
        + gap.len() * chunks.len().saturating_sub(1);
    let mut out = Vec::with_capacity(total);
    for (i, chunk) in chunks.iter().enumerate() {
        out.extend_from_slice(chunk);
        if i + 1 < chunks.len() && !gap.is_empty() {
            out.extend_from_slice(&gap);
        }
    }
    out
}

/// Перевірити, що аудіо придатне до віддачі.
pub fn validate_audio(audio: &[f32]) -> Result<()> {
    if audio.is_empty() {
        bail!("empty audio");
    }
    if audio.iter().any(|s| !s.is_finite()) {
        bail!("audio contains non-finite samples");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wav_has_riff_header() {
        let wav = wav_bytes(&[0.0, 0.1, -0.1], 24_000);
        assert_eq!(&wav[0..4], b"RIFF");
        assert_eq!(&wav[8..12], b"WAVE");
        assert_eq!(&wav[36..40], b"data");
        assert_eq!(wav.len(), 44 + 6);
    }

    #[test]
    fn peak_normalization() {
        let mut a = vec![0.0, 2.0, -1.0];
        normalize_peak(&mut a, 0.99);
        assert!((a[1] - 0.99).abs() < 1e-5);
        assert!((a[2] + 0.495).abs() < 1e-4);
    }

    #[test]
    fn silence_len() {
        assert_eq!(silence(80, 24_000).len(), 1920);
    }
}
