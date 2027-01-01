//! Ядро проєктів LilStudio (`.speechproj`): каскад проєкт -> глава -> репліка,
//! рендеринг через `lilstudio-pipeline` та інвалідація кешу за відбитком моделі.
//!
//! Без Python, без клонування голосу, без Holos-бандлів.

use std::path::Path;

use anyhow::{Context, Result};
use sha2::{Digest, Sha256};
pub use lilstudio_infer::LilttsMeta;
use lilstudio_pipeline::{Pipeline, StyleMix, SynthOptions};
pub use speech_core::{jobs, model, projects, takes};
use speech_core::model::ModelIdentity;
use speech_core::projects::{Chapter, Project};

/// Ідентифікатор родини моделей LilStudio (`liltts`).
pub const MODEL_ID: &str = "liltts";

/// Відбиток для інвалідації кешу тейків: фронтенд + контракт моделі +
/// налаштування голосу/швидкості/стилю + текст глави.
pub fn chapter_fingerprint(
    meta: &LilttsMeta,
    project: &Project,
    chapter: &Chapter,
    opts: &RenderOpts,
) -> String {
    let mut h = Sha256::new();
    h.update(meta.frontend_fingerprint.as_deref().unwrap_or("").as_bytes());
    h.update(meta.sample_rate.to_le_bytes());
    h.update(meta.symbols.join("").as_bytes());
    h.update(meta.voices.join("|").as_bytes());
    h.update(meta.styles.join("|").as_bytes());
    h.update(project.settings.voice.as_deref().unwrap_or("").as_bytes());
    h.update(opts.effective_voice(project).as_bytes());
    h.update(project.settings.speed.to_le_bytes());
    h.update(opts.speed.to_le_bytes());
    h.update(opts.style_strength.to_le_bytes());
    h.update(opts.pitch_shift.to_le_bytes());
    h.update(opts.pitch_range.to_le_bytes());
    for (idx, weight) in &opts.style.weights {
        h.update(idx.to_le_bytes());
        h.update(weight.to_le_bytes());
    }
    h.update(chapter.text.as_bytes());
    format!("{:x}", h.finalize())
}

/// Ідентичність завантаженої `liltts`-моделі для збереження в `.speechproj`.
///
/// `voice_dim = meta.voices.len()`: розмірність one-hot вектора голосу на вході
/// ONNX (`voice_encoder.onnx` у LilStudio не використовується).
pub fn model_identity(model_dir: impl AsRef<Path>, meta: &LilttsMeta) -> Result<ModelIdentity> {
    let dir = model_dir.as_ref();
    let onnx = dir.join("model.onnx");
    let json = dir.join("model.json");
    let identity = ModelIdentity::compute(&onnx, &json, meta.sample_rate, meta.voices.len())?
        .with_id(MODEL_ID)
        .with_variant("onnx");
    identity.validate()?;
    Ok(identity)
}

/// Результат рендерингу однієї глави.
#[derive(Debug, Clone)]
pub struct RenderedChapter {
    pub index: usize,
    pub title: String,
    pub wav: Vec<u8>,
    pub duration_ms: u64,
    pub fingerprint: String,
    pub identity: ModelIdentity,
}

/// Параметри рендерингу репліки/глави.
#[derive(Debug, Clone)]
pub struct RenderOpts {
    pub voice: Option<String>,
    pub speed: f32,
    pub style: StyleMix,
    pub style_strength: f32,
    pub pitch_shift: f32,
    pub pitch_range: f32,
}

impl Default for RenderOpts {
    fn default() -> Self {
        Self {
            voice: None,
            speed: 1.0,
            style: StyleMix::neutral(),
            style_strength: 1.0,
            pitch_shift: 0.0,
            pitch_range: 1.0,
        }
    }
}

impl RenderOpts {
    /// Базові опції з налаштувань проєкту (голос, швидкість).
    pub fn from_project(project: &Project) -> Self {
        Self {
            voice: project.settings.voice.clone(),
            speed: project.settings.speed,
            ..Self::default()
        }
    }

    /// Розпарсити рядок емоційного міксу (напр. `"angry:0.9,шепіт:0.6"`).
    pub fn with_style_spec(mut self, spec: &str, meta: &LilttsMeta) -> Result<Self> {
        self.style = StyleMix::parse(spec, meta).context("parse style mix")?;
        Ok(self)
    }

    /// Голос для синтезу: явний overrides -> налаштування проєкту -> голос за замовчуванням.
    pub fn effective_voice(&self, project: &Project) -> String {
        self.voice
            .clone()
            .or_else(|| project.settings.voice.clone())
            .unwrap_or_else(|| "Siren".into())
    }

    fn synth_options(&self, project: &Project) -> SynthOptions {
        SynthOptions {
            voice: self.effective_voice(project),
            speed: self.speed,
            pitch_shift: self.pitch_shift,
            pitch_range: self.pitch_range,
            style: self.style.clone(),
            style_strength: self.style_strength,
            ..SynthOptions::default()
        }
    }
}

/// Озвучити один фрагмент тексту (репліку) через пайплайн LilStudio.
pub fn render_text(pipeline: &Pipeline, project: &Project, text: &str, opts: &RenderOpts) -> Result<Vec<u8>> {
    pipeline
        .synthesize_wav(text, &opts.synth_options(project))
        .context("render text")
}

/// Озвучити главу проєкту, повертаючи WAV та відбиток для кешування тейків.
pub fn render_chapter(
    pipeline: &Pipeline,
    model_dir: impl AsRef<Path>,
    project: &Project,
    chapter: &Chapter,
    opts: &RenderOpts,
) -> Result<RenderedChapter> {
    let text = chapter.text.trim();
    if text.is_empty() {
        anyhow::bail!("chapter {} is empty", chapter.index);
    }
    let wav = render_text(pipeline, project, text, opts)?;
    let pcm_bytes = wav.len().saturating_sub(44) as u64;
    let duration_ms = pcm_bytes * 1000 / (pipeline.tts().meta.sample_rate as u64 * 2);
    Ok(RenderedChapter {
        index: chapter.index,
        title: chapter.title.clone(),
        wav,
        duration_ms,
        fingerprint: chapter_fingerprint(&pipeline.tts().meta, project, chapter, opts),
        identity: model_identity(model_dir, &pipeline.tts().meta)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use lilstudio_infer::LilttsMeta;

    fn meta() -> LilttsMeta {
        LilttsMeta {
            sample_rate: 24_000,
            hop: 256,
            voices: vec!["Siren".into(), "Boyd".into()],
            styles: vec!["angry".into(), "whispers".into()],
            symbols: vec!["a".into()],
            max_tokens: 100,
            max_frames: 1000,
            step: None,
            frontend: None,
            frontend_fingerprint: Some("fp1".into()),
            inputs: vec![],
            outputs: vec![],
            speed_per_symbol: true,
        }
    }

    #[test]
    fn fingerprint_changes_on_text_and_voice() {
        let meta = meta();
        let mut project = Project::new("Книга");
        let chapter = Chapter::new(0, "Розділ 1", "Привіт, світе!");
        let opts = RenderOpts::from_project(&project);
        let a = chapter_fingerprint(&meta, &project, &chapter, &opts);
        assert_eq!(a, chapter_fingerprint(&meta, &project, &chapter, &opts));

        let mut other = chapter.clone();
        other.text.push(' ');
        assert_ne!(a, chapter_fingerprint(&meta, &project, &other, &opts));

        project.settings.voice = Some("Boyd".into());
        assert_ne!(a, chapter_fingerprint(&meta, &project, &chapter, &opts));
        assert_eq!("Siren", RenderOpts::default().effective_voice(&Project::new("t")));
    }

    #[test]
    fn style_spec_supports_ukrainian_aliases() {
        let opts = RenderOpts::default()
            .with_style_spec("злість:0.8,шепіт:0.4", &meta())
            .unwrap();
        assert_eq!(opts.style.weights, vec![(0, 0.8), (1, 0.4)]);
        assert!(RenderOpts::default().with_style_spec("невідомий:0.5", &meta()).is_err());
    }
}
