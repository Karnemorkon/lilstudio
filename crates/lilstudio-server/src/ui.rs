//! Веб-студія LilStudio: Axum + Askama + htmx (вбудовані ассети, без Node/React).

use askama::Template;
use askama_web::WebTemplate;
use axum::{
    extract::{Form, Path, State},
    http::{header, StatusCode},
    response::{IntoResponse, Response},
};
use lilstudio_pipeline::{StyleMix, SynthOptions};
use serde::Deserialize;
use tracing::error;

use crate::{validate_stress_user_text, write_stress_user_file, AppState};

/// Обмежений кеш згенерованих WAV для відтворення в браузері.
pub struct AudioCache {
    next_id: u64,
    items: Vec<(String, Vec<u8>)>,
    max_items: usize,
}

impl AudioCache {
    pub fn new(max_items: usize) -> Self {
        Self { next_id: 0, items: Vec::new(), max_items: max_items.max(1) }
    }

    pub fn insert(&mut self, wav: Vec<u8>) -> String {
        self.next_id += 1;
        let id = format!("{:016x}-{}", std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0), self.next_id);
        self.items.push((id.clone(), wav));
        if self.items.len() > self.max_items {
            let excess = self.items.len() - self.max_items;
            self.items.drain(..excess);
        }
        id
    }

    pub fn get(&self, id: &str) -> Option<&[u8]> {
        self.items.iter().find(|(k, _)| k == id).map(|(_, v)| v.as_slice())
    }
}

#[derive(Template, WebTemplate)]
#[template(path = "index.html")]
pub struct IndexTemplate {
    pub tts_dir: String,
    pub voices: Vec<String>,
    pub default_voice: String,
    pub styles: Vec<(String, String)>,
    pub sample_rate: u32,
    pub normalizer: bool,
    pub stressor: bool,
    pub trie: bool,
    pub max_chars: usize,
    pub su_entries: usize,
    pub su_text: String,
    pub su_status: String,
}

#[derive(Template, WebTemplate)]
#[template(path = "partials/result.html")]
pub struct ResultTemplate {
    pub id: String,
    pub voice: String,
    pub style: String,
    pub speed: String,
    pub seconds: String,
    pub preview: String,
}

#[derive(Template, WebTemplate)]
#[template(path = "partials/error.html")]
pub struct ErrorTemplate {
    pub message: String,
}

#[derive(Template, WebTemplate)]
#[template(path = "partials/stress_user.html")]
pub struct StressUserTemplate {
    pub su_entries: usize,
    pub su_text: String,
    pub su_status: String,
}

#[derive(Debug, Deserialize)]
pub struct SynthForm {
    pub input: String,
    pub voice: Option<String>,
    #[serde(default)]
    pub style: String,
    #[serde(default = "one")]
    pub style_strength: f32,
    #[serde(default = "default_speed")]
    pub speed: f32,
    #[serde(default)]
    pub pitch_shift: f32,
    #[serde(default = "one")]
    pub pitch_range: f32,
}

fn one() -> f32 { 1.0 }
fn default_speed() -> f32 { 0.9 }

#[derive(Debug, Deserialize)]
pub struct StressUserForm {
    pub text: String,
}

pub async fn ui_index(State(state): State<AppState>) -> IndexTemplate {
    let (voices, su_entries, su_text, styles) = {
        let p = state.pipeline.lock().unwrap_or_else(|e| e.into_inner());
        let styles = styles_for_ui(p.tts().meta.styles.len())
            .into_iter().map(|(s, _)| { let label = style_label(&s); (s, label) }).collect();
        (p.tts().meta.voices.clone(), p.stress_user_len(), p.stress_user_text(), styles)
    };
    IndexTemplate {
        tts_dir: state.model.tts_dir.clone(),
        default_voice: state.default_voice.clone(),
        voices,
        styles,
        sample_rate: state.model.sample_rate,
        normalizer: state.model.normalizer,
        stressor: state.model.stressor,
        trie: state.model.trie,
        max_chars: if state.max_chars > 0 { state.max_chars } else { 2000 },
        su_entries,
        su_text,
        su_status: String::new(),
    }
}

pub(crate) fn style_label(style: &str) -> String {
    let labels = [
        ("excited", "захват"), ("angry", "злість"), ("happy", "радість"),
        ("annoyed", "роздратування"), ("sad", "сум"), ("surprised", "подив"),
        ("thoughtful", "задума"), ("curious", "цікавість"), ("whispers", "шепіт"),
        ("shouting", "крик"), ("sarcastic", "сарказм"), ("laughing", "сміх"),
    ];
    let ua = labels.iter().find(|(en, _)| *en == style).map(|(_, ua)| *ua).unwrap_or(style);
    format!("{ua} ({style})")
}

pub async fn ui_synthesize(
    State(state): State<AppState>,
    Form(form): Form<SynthForm>,
) -> Response {
    let text = form.input.trim().to_string();
    if text.is_empty() {
        return ui_error(StatusCode::BAD_REQUEST, "порожній текст");
    }
    if state.max_chars > 0 && text.chars().count() > state.max_chars {
        return ui_error(StatusCode::BAD_REQUEST, "текст перевищує ліміт символів");
    }
    if !(0.25..=4.0).contains(&form.speed) || !form.speed.is_finite() {
        return ui_error(StatusCode::BAD_REQUEST, "швидкість має бути в межах [0.25, 4.0]");
    }
    if !(-2.0..=2.0).contains(&form.pitch_shift) || !form.pitch_shift.is_finite() {
        return ui_error(StatusCode::BAD_REQUEST, "зсув тону має бути в межах [-2, 2]");
    }
    if !(0.0..=2.0).contains(&form.pitch_range) || !form.pitch_range.is_finite() {
        return ui_error(StatusCode::BAD_REQUEST, "діапазон тону має бути в межах [0, 2]");
    }
    if !(0.0..=1.0).contains(&form.style_strength) || !form.style_strength.is_finite() {
        return ui_error(StatusCode::BAD_REQUEST, "сила стилю має бути в межах [0, 1]");
    }

    let (known_voices, styles_len) = {
        let p = state.pipeline.lock().unwrap_or_else(|e| e.into_inner());
        (p.tts().meta.voices.clone(), p.tts().meta.styles.len())
    };
    let voice = form.voice.unwrap_or_else(|| state.default_voice.clone());
    if !known_voices.iter().any(|v| *v == voice) {
        return ui_error(StatusCode::BAD_REQUEST, "невідомий голос");
    }
    let style = form.style.trim();
    let style_mix = if style.is_empty() {
        StyleMix::neutral()
    } else {
        let Some(idx) = styles_for_ui(styles_len).into_iter()
            .find(|(s, _)| s == style)
            .map(|(_, i)| i)
        else {
            return ui_error(StatusCode::BAD_REQUEST, "невідомий стиль");
        };
        StyleMix { weights: vec![(idx, form.style_strength)] }
    };

    let opts = SynthOptions {
        voice: voice.clone(),
        speed: form.speed,
        pitch_shift: form.pitch_shift,
        pitch_range: form.pitch_range,
        style: style_mix,
        ..SynthOptions::default()
    };
    let preview: String = text.chars().take(180).collect();
    let preview = if text.chars().count() > 180 { format!("{preview}…") } else { preview };

    let pipeline = state.pipeline.clone();
    let cache = state.audio_cache.clone();
    let result = tokio::task::spawn_blocking(move || {
        let p = pipeline.lock().unwrap_or_else(|e| e.into_inner());
        let wav = p.synthesize_wav(&text, &opts)?;
        let seconds = (wav.len().saturating_sub(44)) as f32
            / (state.model.sample_rate as f32 * 2.0);
        let mut c = cache.lock().unwrap_or_else(|e| e.into_inner());
        let id = c.insert(wav);
        Ok::<_, anyhow::Error>((id, seconds))
    })
    .await;

    match result {
        Ok(Ok((id, seconds))) => ResultTemplate {
            id,
            voice,
            style: if style.is_empty() { "нейтральна".into() } else { style.to_string() },
            speed: format!("{:.2}", form.speed),
            seconds: format!("{seconds:.2}"),
            preview,
        }
            .into_response(),
        Ok(Err(e)) => {
            error!(error = %e, "ui synthesis failed");
            ui_error(StatusCode::INTERNAL_SERVER_ERROR, &e.to_string())
        }
        Err(e) => {
            error!(error = %e, "ui synthesis task panicked");
            ui_error(StatusCode::INTERNAL_SERVER_ERROR, "внутрішня помилка")
        }
    }
}

/// Повернути список `(назва стилю, індекс у StyleMix)` у порядку `model.json::styles`.
pub(crate) fn styles_for_ui(len: usize) -> Vec<(String, usize)> {
    // Порядок стилів фіксований контрактом model.json; індекси збігаються з StyleMix.
    const ORDER: &[&str] = &[
        "excited", "angry", "happy", "annoyed", "sad", "surprised",
        "thoughtful", "curious", "whispers", "shouting", "sarcastic", "laughing",
    ];
    ORDER.iter().take(len).enumerate().map(|(i, s)| (s.to_string(), i)).collect()
}

pub async fn ui_audio(
    State(state): State<AppState>,
    Path(id): Path<String>,
) -> Response {
    let wav = {
        let cache = state.audio_cache.lock().unwrap_or_else(|e| e.into_inner());
        cache.get(&id).map(|v| v.to_vec())
    };
    match wav {
        Some(wav) => (StatusCode::OK, [(header::CONTENT_TYPE, "audio/wav")], wav).into_response(),
        None => (StatusCode::NOT_FOUND, "audio not found").into_response(),
    }
}

pub async fn ui_stress_user_put(
    State(state): State<AppState>,
    Form(form): Form<StressUserForm>,
) -> Response {
    let Some(path) = state.model.stress_user.clone() else {
        return ui_error(StatusCode::BAD_REQUEST, "шлях stress_user.txt не налаштований");
    };
    if let Err(msg) = validate_stress_user_text(&form.text) {
        return ui_error(StatusCode::BAD_REQUEST, msg);
    }
    let user = lilstudio_pipeline::StressUser::from_str(&form.text);
    let text = user.to_file_text();
    let entries = user.len();
    if let Err(e) = write_stress_user_file(std::path::Path::new(&path), &text) {
        return ui_error(StatusCode::INTERNAL_SERVER_ERROR, &format!("не вдалося зберегти: {e}"));
    }
    {
        let mut p = state.pipeline.lock().unwrap_or_else(|e| e.into_inner());
        p.set_stress_user(user);
    }
    StressUserTemplate { su_entries: entries, su_text: text, su_status: "Збережено".into() }.into_response()
}

fn ui_error(status: StatusCode, message: &str) -> Response {
    (status, ErrorTemplate { message: message.to_string() }).into_response()
}

pub const HTMX_JS: &str = include_str!("../assets/htmx.min.js");
pub const STUDIO_CSS: &str = include_str!("../assets/studio.css");
