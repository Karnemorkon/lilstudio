//! End-to-end TTS pipeline, сумісний з референсом `liltts-service`.
//!
//! Порядок: `lilnormalizer-uk` (вербалізація) -> `lilstressor-uk`/`stress.trie`
//! (наголоси) -> ручні overrides (`stress_user.txt`) -> split речень ->
//! `liltts.ukrainian.normalize` -> `phonemize(auto_stress=False)` -> ONNX ->
//! конкатенація з паузою 80 мс + peak normalize 0.99.

use std::path::Path;

use anyhow::{bail, Context, Result};
use fancy_regex::Regex;
use lilstudio_audio::{join_with_silence, normalize_peak, wav_bytes};
use lilstudio_infer::{LilttsInferencer, SpeedSpec, SynthRequest};
pub use lilstudio_infer::StyleMix;
use lilstudio_normalizer::OnnxNormalizer;
use lilstudio_stress::{stress_text, OnnxStressor, StressTrie};
use lilstudio_text::frontend::{parse_speed_tags, strip_unsupported_markup};
use lilstudio_text::g2p::phonemize;
use lilstudio_text::normalize::normalize;
use lilstudio_text::stress_dict::apply_manual_marks;
pub use lilstudio_text::stress_dict::StressUser;

#[derive(Debug, Clone)]
pub struct SynthOptions {
    pub voice: String,
    pub speed: f32,
    pub pitch_shift: f32,
    pub pitch_range: f32,
    pub style: StyleMix,
    pub style_strength: f32,
    pub silence_ms: u32,
    pub target_peak: f32,
}

impl Default for SynthOptions {
    fn default() -> Self {
        Self {
            voice: "Siren".into(),
            speed: 1.0,
            pitch_shift: 0.0,
            pitch_range: 1.0,
            style: StyleMix::neutral(),
            style_strength: 1.0,
            silence_ms: 80,
            target_peak: 0.99,
        }
    }
}

pub struct Pipeline {
    normalizer: Option<OnnxNormalizer>,
    stressor: Option<OnnxStressor>,
    trie: Option<StressTrie>,
    stress_user: StressUser,
    tts: LilttsInferencer,
}

impl Pipeline {
    pub fn new(tts: LilttsInferencer) -> Self {
        Self {
            normalizer: None,
            stressor: None,
            trie: None,
            stress_user: StressUser::default(),
            tts,
        }
    }

    pub fn with_normalizer(mut self, n: OnnxNormalizer) -> Self {
        self.normalizer = Some(n);
        self
    }
    pub fn with_stressor(mut self, s: OnnxStressor) -> Self {
        self.stressor = Some(s);
        self
    }
    pub fn with_trie(mut self, t: StressTrie) -> Self {
        self.trie = Some(t);
        self
    }
    pub fn with_stress_user(mut self, u: StressUser) -> Self {
        self.stress_user = u;
        self
    }

    pub fn set_stress_user(&mut self, u: StressUser) {
        self.stress_user = u;
    }

    pub fn tts(&self) -> &LilttsInferencer {
        &self.tts
    }

    /// Завантажити пайплайн з каталогу моделей.
    ///
    /// Очікувана структура (гнучка):
    /// - `tts_dir` або `dir/liltts` або `dir/tts` містить `model.onnx` + `model.json`
    /// - `normalizer_dir` або `dir/lilnormalizer-uk` або `dir/lilnormalizer-uk/onnx`
    /// - `stressor_dir` або `dir/lilstressor-uk`
    /// - `stress.trie` (опційно) за `trie_path` або у відомих місцях
    pub fn open(
        tts_dir: impl AsRef<Path>,
        normalizer_dir: Option<impl AsRef<Path>>,
        stressor_dir: Option<impl AsRef<Path>>,
        trie_path: Option<impl AsRef<Path>>,
        intra_threads: i16,
    ) -> Result<Self> {
        let tts = LilttsInferencer::open(tts_dir.as_ref(), intra_threads)
            .context("open TTS model")?;
        let normalizer = match normalizer_dir {
            Some(p) => Some(OnnxNormalizer::open(p.as_ref(), intra_threads).context("open normalizer")?),
            None => None,
        };
        let stressor = match stressor_dir {
            Some(p) => Some(OnnxStressor::open(p.as_ref(), intra_threads).context("open stressor")?),
            None => None,
        };
        let trie = match trie_path {
            Some(p) => Some(StressTrie::open(p.as_ref()).context("open stress.trie")?),
            None => None,
        };
        Ok(Self { normalizer, stressor, trie, stress_user: StressUser::default(), tts })
    }

    pub fn load_stress_user(&mut self, path: impl AsRef<Path>) -> Result<()> {
        let u = StressUser::from_file(path.as_ref())?;
        self.stress_user = u;
        Ok(())
    }

    /// Поточний вміст користувацького словника наголосів (канонічний формат файлу).
    pub fn stress_user_text(&self) -> String {
        self.stress_user.to_file_text()
    }

    /// Кількість записів у користувацькому словнику наголосів.
    pub fn stress_user_len(&self) -> usize {
        self.stress_user.len()
    }

    /// Синтезувати текст у float32 PCM (mono 24 kHz).
    pub fn synthesize(&self, text: &str, opts: &SynthOptions) -> Result<Vec<f32>> {
        let text = strip_unsupported_markup(text.trim());
        if text.trim().is_empty() {
            bail!("empty input");
        }

        // Parse [speed=...] tags first (they must survive normalizer as structure).
        let segments = parse_speed_tags(&text).context("invalid speed markup")?;
        let mut waves: Vec<Vec<f32>> = Vec::new();
        for seg in segments {
            let seg_text = seg.text.trim();
            if seg_text.is_empty() {
                continue;
            }
            let mut seg_opts = opts.clone();
            if let Some(f) = seg.factor {
                seg_opts.speed = (opts.speed * f).clamp(0.25, 4.0);
            }
            let mut w = self.synthesize_plain(seg_text, &seg_opts)?;
            if !w.is_empty() {
                waves.push(w.drain(..).collect());
            }
        }
        if waves.is_empty() {
            bail!("nothing to pronounce");
        }
        // segments already include sentence-level pauses inside synthesize_plain; join without extra gap
        let mut audio: Vec<f32> = Vec::with_capacity(waves.iter().map(|w| w.len()).sum());
        for w in waves {
            audio.extend_from_slice(&w);
        }
        normalize_peak(&mut audio, opts.target_peak);
        lilstudio_audio::validate_audio(&audio)?;
        Ok(audio)
    }

    fn synthesize_plain(&self, text: &str, opts: &SynthOptions) -> Result<Vec<f32>> {
        // 1) neural verbalization
        let verbalized = match &self.normalizer {
            Some(n) => n.normalize(text).context("normalizer failed")?,
            None => text.to_string(),
        };

        // 2) preserve manual stress marks (+/acute) from user dict/input, then run auto stress.
        //    OnnxStressor strips existing marks, so we reapply manual marks after.
        let (with_manual, _) = apply_manual_marks(&verbalized, &self.stress_user);
        let stressed = stress_text(&with_manual, self.stressor.as_ref(), self.trie.as_ref())
            .context("stress failed")?;
        let (stressed, _) = apply_manual_marks(&stressed, &self.stress_user);

        // 3) sentence split
        let sentences = split_sentences(&stressed);
        let mut chunks: Vec<Vec<f32>> = Vec::new();
        for sentence in sentences {
            let sentence = sentence.trim();
            if sentence.is_empty() {
                continue;
            }
            let wave = self.say_piece(sentence, opts)?;
            if !wave.is_empty() {
                chunks.push(wave);
            }
        }
        if chunks.is_empty() {
            return Ok(Vec::new());
        }
        let mut audio = join_with_silence(&chunks, opts.silence_ms, self.tts.meta.sample_rate);
        normalize_peak(&mut audio, opts.target_peak);
        Ok(audio)
    }

    /// Синтезувати текст у WAV bytes.
    pub fn synthesize_wav(&self, text: &str, opts: &SynthOptions) -> Result<Vec<u8>> {
        let audio = self.synthesize(text, opts)?;
        Ok(wav_bytes(&audio, self.tts.meta.sample_rate))
    }

    fn say_piece(&self, piece: &str, opts: &SynthOptions) -> Result<Vec<f32>> {
        // 5) liltts normalization (acute -> ˈ, numbers/abbrev safety, apostrophe cleanup)
        let norm = normalize(piece);
        let ph = match phonemize(&norm, None::<&fn(&str) -> Option<String>>) {
            Ok(p) => p,
            Err(_) => return Ok(Vec::new()),
        };
        let max_tokens = self.tts.meta.max_tokens.saturating_sub(32).max(1);
        if ph.ids.len() > max_tokens {
            // recursive split on whitespace, like reference
            let words: Vec<&str> = piece.split_whitespace().collect();
            if words.len() <= 1 {
                // hard trim fallback
                return self.run_phonemes_trimmed(&ph.ids, &ph.stress, max_tokens, opts);
            }
            let mid = words.len() / 2;
            let left = words[..mid].join(" ");
            let right = words[mid..].join(" ");
            let mut out = self.say_piece(&left, opts)?;
            out.extend(self.say_piece(&right, opts)?);
            return Ok(out);
        }
        if ph.ids.is_empty() {
            return Ok(Vec::new());
        }
        let req = SynthRequest {
            tokens: ph.ids,
            stress: ph.stress,
            voice: opts.voice.clone(),
            speed: SpeedSpec::Uniform(opts.speed),
            pitch_shift: opts.pitch_shift,
            pitch_range: opts.pitch_range,
            style: opts.style.clone(),
            style_strength: opts.style_strength,
        };
        let out = self.tts.synthesize(&req).context("ONNX synth failed")?;
        Ok(out.audio)
    }

    fn run_phonemes_trimmed(
        &self,
        ids: &[i64],
        stress: &[i64],
        max_tokens: usize,
        opts: &SynthOptions,
    ) -> Result<Vec<f32>> {
        let end = ids.len().min(max_tokens);
        let req = SynthRequest {
            tokens: ids[..end].to_vec(),
            stress: stress[..end].to_vec(),
            voice: opts.voice.clone(),
            speed: SpeedSpec::Uniform(opts.speed),
            pitch_shift: opts.pitch_shift,
            pitch_range: opts.pitch_range,
            style: opts.style.clone(),
            style_strength: opts.style_strength,
        };
        let out = self.tts.synthesize(&req)?;
        Ok(out.audio)
    }
}

fn split_sentences(text: &str) -> Vec<String> {
    // Same shape as reference: (?<=[.!?…])\s+
    let re = Regex::new(r"(?<=[.!?…])\s+").expect("valid sentence regex");
    let mut parts = Vec::new();
    let mut last = 0;
    // fancy-regex find_iter
    let mut it = re.find_iter(text);
    while let Some(m) = it.next() {
        let Ok(m) = m else { break; };
        parts.push(text[last..m.start()].to_string());
        last = m.end();
    }
    parts.push(text[last..].to_string());
    parts.into_iter().filter(|s| !s.trim().is_empty()).collect()
}

pub fn default_synth_options() -> SynthOptions {
    SynthOptions::default()
}
