//! HTTP-сервер LilStudio: OpenAI-сумісний TTS API + веб-студія (Askama + htmx).
//!
//! Може запускатись як окремий бінарник або бути вбудованим у нативний десктоп.

pub mod studio;
pub mod ui;

use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use anyhow::{Context, Result};
use axum::{
    extract::{DefaultBodyLimit, State},
    http::{header, StatusCode},
    response::{IntoResponse, Response},
    routing::{get, post, put},
    Json, Router,
};
use clap::Parser;
use lilstudio_pipeline::{Pipeline, StyleMix, SynthOptions};
use serde::{Deserialize, Serialize};
use tower_http::cors::{Any, CorsLayer};
use tracing::{error, info, warn};

/// Кількість ONNX intra-op потоків за замовчуванням: ~80% логічних ядер
/// (з урахуванням CPU-квоти/affinity), мінімум 1. Перевизначається `--threads` / `LILSTUDIO_THREADS`.
pub fn default_threads() -> i16 {
    let cpus = std::thread::available_parallelism()
        .map(|v| v.get())
        .unwrap_or(4);
    let target = (cpus * 4 + 2) / 5; // round(0.8 * cpus)
    target.clamp(1, i16::MAX as usize) as i16
}

#[derive(Parser, Debug, Clone)]
#[command(name = "lilstudio-server", version, about = "Minimal LilStudio TTS server")]
pub struct Args {
    /// HTTP listen address
    #[arg(long, env = "LILSTUDIO_HTTP_ADDR", default_value = "127.0.0.1:8010")]
    pub http_addr: SocketAddr,

    /// Root models dir (auto-discovery: liltts/, lilstressor-uk/, lilnormalizer-uk/onnx, stress.trie)
    #[arg(long, env = "LILSTUDIO_MODELS_DIR")]
    pub models_dir: Option<PathBuf>,

    /// Directory containing liltts model files (model.onnx + model.json)
    #[arg(long, env = "LILSTUDIO_TTS_DIR")]
    pub tts_dir: Option<PathBuf>,

    /// Directory containing lilnormalizer-uk ONNX files (config.json + *.onnx)
    #[arg(long, env = "LILSTUDIO_NORMALIZER_DIR")]
    pub normalizer_dir: Option<PathBuf>,

    /// Directory containing lilstressor-uk model files (model.onnx + config.json)
    #[arg(long, env = "LILSTUDIO_STRESSOR_DIR")]
    pub stressor_dir: Option<PathBuf>,

    /// Path to stress.trie (Ukrainian word-stress dictionary)
    #[arg(long, env = "LILSTUDIO_STRESS_TRIE")]
    pub stress_trie: Option<PathBuf>,

    /// Optional stress_user.txt with manual stress overrides (format: ка+ва)
    #[arg(long, env = "LILSTUDIO_STRESS_USER")]
    pub stress_user: Option<PathBuf>,

    /// Max input chars (0 = unlimited)
    #[arg(long, env = "LILSTUDIO_MAX_CHARS", default_value_t = 2000)]
    pub max_chars: usize,

    /// Max request body bytes
    #[arg(long, env = "LILSTUDIO_MAX_BODY_BYTES", default_value_t = 262144)]
    pub max_body_bytes: usize,

    /// ONNX intra-op threads (за замовчуванням ~80% логічних ядер)
    #[arg(long, env = "LILSTUDIO_THREADS", default_value_t = default_threads())]
    pub threads: i16,

    /// Directory for saved `.speechproj` files (optional; editor works in-memory otherwise)
    #[arg(long, env = "LILSTUDIO_PROJECTS_DIR")]
    pub projects_dir: Option<PathBuf>,

    /// Optional sherpa-onnx `nemo_ctc` model dir (`model.int8.onnx` + `tokens.txt`) for ASR QC
    #[arg(long, env = "LILSTUDIO_ASR_MODEL_DIR")]
    pub asr_model_dir: Option<PathBuf>,

    /// ASR model name shown in QC report
    #[arg(long, env = "LILSTUDIO_ASR_MODEL_NAME", default_value = "sherpa-onnx-gigaam-ukrainian-ctc-int8")]
    pub asr_model_name: String,

    /// ASR model license shown in QC report
    #[arg(long, env = "LILSTUDIO_ASR_MODEL_LICENSE", default_value = "MIT")]
    pub asr_model_license: String,
}

#[derive(Clone)]
pub struct AppState {
    pub(crate) pipeline: Arc<Mutex<Pipeline>>,
    pub(crate) default_voice: String,
    pub(crate) max_chars: usize,
    pub(crate) model: ModelInfo,
    pub(crate) audio_cache: Arc<Mutex<ui::AudioCache>>,
    pub(crate) projects_dir: Option<PathBuf>,
    pub(crate) studio: Arc<Mutex<studio::Studio>>,
    #[cfg(feature = "sherpa")]
    pub(crate) asr: Option<Arc<studio::AsrEngine>>,
}

#[derive(Debug, Deserialize)]
struct SpeechIn {
    #[allow(dead_code)]
    model: Option<String>,
    input: String,
    voice: Option<String>,
    #[serde(default = "default_format")]
    response_format: String,
    #[serde(default = "default_speed")]
    speed: f32,
    /// Емоційний мікс, напр. `"angry:0.9,whispers:0.6"` або українські аліаси
    #[serde(default)]
    style: Option<String>,
    #[serde(default = "default_style_strength")]
    style_strength: f32,
}

fn default_format() -> String {
    "wav".into()
}
fn default_speed() -> f32 {
    0.9
}
fn default_style_strength() -> f32 {
    1.0
}

#[derive(Serialize)]
struct HealthOut {
    status: &'static str,
    engine: &'static str,
    voices: usize,
    sample_rate: u32,
    model: ModelInfo,
    asr_model: Option<String>,
}

#[derive(Serialize, Clone)]
pub(crate) struct ModelInfo {
    pub(crate) tts_dir: String,
    pub(crate) sample_rate: u32,
    pub(crate) normalizer: bool,
    pub(crate) stressor: bool,
    pub(crate) trie: bool,
    pub(crate) stress_user: Option<String>,
    /// Завантажена модель Back-ASR для QC (якщо увімкнено feature `sherpa`).
    pub(crate) asr_model: Option<String>,
}

#[derive(Deserialize)]
struct StressUserPayload {
    text: String,
}

#[derive(Serialize)]
struct StressUserOut {
    path: Option<String>,
    entries: usize,
    text: String,
}

/// Завантажити моделі й зібрати стан сервера (без прив'язки до порту).
pub fn build_state(args: &Args) -> Result<AppState> {
    let resolved = resolve_paths(args)?;
    info!(
        tts_dir = %resolved.tts_dir.display(),
        normalizer = ?resolved.normalizer_dir,
        stressor = ?resolved.stressor_dir,
        trie = ?resolved.stress_trie,
        stress_user = ?args.stress_user,
        "resolved model paths"
    );

    info!("loading models...");
    info!(threads = args.threads, "ONNX intra-op threads");
    let mut pipeline = Pipeline::open(
        &resolved.tts_dir,
        resolved.normalizer_dir.as_ref(),
        resolved.stressor_dir.as_ref(),
        resolved.stress_trie.as_ref(),
        args.threads,
    )
    .context("failed to load pipeline")?;
    if let Some(path) = &args.stress_user {
        if path.exists() {
            pipeline.load_stress_user(path).with_context(|| format!("load stress_user {}", path.display()))?;
            info!(path = %path.display(), "loaded stress_user");
        } else {
            warn!(path = %path.display(), "stress_user file does not exist yet; will be created on PUT");
        }
    }
    let voices = pipeline.tts().meta.voices.clone();
    let sample_rate = pipeline.tts().meta.sample_rate;
    let default_voice = voices.first().cloned().unwrap_or_else(|| "Siren".into());
    info!(voices = voices.len(), sample_rate, default_voice = %default_voice, "pipeline ready");

    #[cfg(feature = "sherpa")]
    let (asr, asr_model) = match &args.asr_model_dir {
        Some(dir) => match studio::AsrEngine::open_nemo_ctc(
            dir,
            &args.asr_model_name,
            &args.asr_model_license,
            args.threads as i32,
        ) {
            Ok(engine) => {
                info!(dir = %dir.display(), name = %args.asr_model_name, "ASR QC engine ready");
                (Some(Arc::new(engine)), Some(args.asr_model_name.clone()))
            }
            Err(e) => {
                warn!(dir = %dir.display(), error = %e, "failed to load ASR QC engine; QC disabled");
                (None, None)
            }
        },
        None => (None, None),
    };
    #[cfg(not(feature = "sherpa"))]
    let asr_model: Option<String> = None;

    let model_info = ModelInfo {
        tts_dir: resolved.tts_dir.display().to_string(),
        sample_rate,
        normalizer: resolved.normalizer_dir.is_some(),
        stressor: resolved.stressor_dir.is_some(),
        trie: resolved.stress_trie.is_some(),
        stress_user: args.stress_user.as_ref().map(|p| p.display().to_string()),
        asr_model: asr_model.clone(),
    };

    Ok(AppState {
        pipeline: Arc::new(Mutex::new(pipeline)),
        default_voice: default_voice.clone(),
        max_chars: args.max_chars,
        model: model_info,
        audio_cache: Arc::new(Mutex::new(ui::AudioCache::new(64))),
        projects_dir: args.projects_dir.clone(),
        studio: Arc::new(Mutex::new(studio::Studio::new(&default_voice))),
        #[cfg(feature = "sherpa")]
        asr,
    })
}

/// Зібрати Axum-роутер (використовується бінарником і вбудованим desktop-сервером).
pub fn app_router(state: AppState, max_body_bytes: usize) -> Router {
    Router::new()
        .route("/", get(ui::ui_index))
        .route("/static/htmx.min.js", get(static_htmx))
        .route("/static/studio.css", get(static_css))
        .route("/ui/synthesize", post(ui::ui_synthesize))
        .route("/ui/stress-user", put(ui::ui_stress_user_put))
        .route("/ui/audio/{id}", get(ui::ui_audio))
        .route("/ui/studio", get(studio::studio_get))
        .route("/ui/studio/import", post(studio::studio_import))
        .route("/ui/studio/chapter", post(studio::studio_chapter))
        .route("/ui/studio/role", post(studio::studio_role))
        .route("/ui/studio/line/select", post(studio::studio_line_select))
        .route("/ui/studio/line/save", post(studio::studio_line_save))
        .route("/ui/studio/line/render", post(studio::studio_line_render))
        .route("/ui/studio/chapter/render", post(studio::studio_chapter_render))
        .route("/ui/studio/export", post(studio::studio_export))
        .route("/ui/studio/download/{id}", get(studio::studio_download))
        .route("/ui/studio/save", post(studio::studio_save))
        .route("/ui/studio/qc-toggle", post(studio::studio_qc_toggle))
        .route("/ui/studio/qc", post(studio::studio_qc))
        .route("/ui/studio/events", get(studio::studio_events))
        .route("/healthz", get(healthz))
        .route("/api/voices", get(list_voices))
        .route("/api/model", get(api_model))
        .route("/api/stress-user", get(get_stress_user).put(put_stress_user))
        .route("/v1/audio/speech", post(speech))
        .layer(DefaultBodyLimit::max(max_body_bytes))
        .layer(
            CorsLayer::new()
                .allow_origin(Any)
                .allow_methods(Any)
                .allow_headers(Any),
        )
        .with_state(state)
}

/// Запустити сервер на вже прив'язаному слухачі (дозволяє обрати порт `0`).
pub async fn serve(args: Args, listener: tokio::net::TcpListener) -> Result<()> {
    let state = build_state(&args)?;
    let app = app_router(state, args.max_body_bytes);
    info!(addr = %listener.local_addr()?, "listening");
    axum::serve(listener, app).await?;
    Ok(())
}

/// Запустити сервер на адресі з `args.http_addr`.
pub async fn bind_and_serve(args: Args) -> Result<()> {
    let listener = tokio::net::TcpListener::bind(args.http_addr).await?;
    serve(args, listener).await
}

async fn healthz(State(state): State<AppState>) -> Json<HealthOut> {
    let (voices, sample_rate) = {
        let p = state.pipeline.lock().unwrap_or_else(|e| e.into_inner());
        (p.tts().meta.voices.len(), p.tts().meta.sample_rate)
    };
    Json(HealthOut {
        status: "ok",
        engine: "lilstudio-onnx",
        voices,
        sample_rate,
        model: state.model.clone(),
        asr_model: state.model.asr_model.clone(),
    })
}

async fn api_model(State(state): State<AppState>) -> Json<ModelInfo> {
    Json(state.model)
}

async fn list_voices(State(state): State<AppState>) -> Json<serde_json::Value> {
    let (voices, default) = {
        let p = state.pipeline.lock().unwrap_or_else(|e| e.into_inner());
        (p.tts().meta.voices.clone(), state.default_voice.clone())
    };
    Json(serde_json::json!({ "voices": voices, "default": default }))
}

async fn speech(State(state): State<AppState>, Json(inp): Json<SpeechIn>) -> Response {
    let text = inp.input.trim().to_string();
    if text.is_empty() {
        return bad_request("empty input");
    }
    let chars = text.chars().count();
    if state.max_chars > 0 && chars > state.max_chars {
        return bad_request(&format!("input too long: {chars} chars > max {}", state.max_chars));
    }
    if inp.response_format != "wav" {
        return bad_request("only response_format=wav is supported");
    }
    let requested_voice = inp.voice.clone();
    let voice = inp.voice.unwrap_or_else(|| state.default_voice.clone());
    let speed = if inp.speed.is_finite() && inp.speed > 0.0 { inp.speed } else { 1.0 };
    if !(0.25..=4.0).contains(&speed) {
        return bad_request("speed must be within [0.25, 4.0]");
    }

    let pipeline = state.pipeline.clone();
    let (known_voices, style_mix) = {
        let p = pipeline.lock().unwrap_or_else(|e| e.into_inner());
        let voices = p.tts().meta.voices.clone();
        let style = match inp.style.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            Some(spec) => match StyleMix::parse(spec, &p.tts().meta) {
                Ok(mix) => mix,
                Err(e) => return bad_request(&format!("invalid style: {e}")),
            },
            None => StyleMix::neutral(),
        };
        (voices, style)
    };
    if let Some(v) = &requested_voice {
        if !known_voices.iter().any(|x| x == v) {
            return bad_request(&format!("unknown voice `{v}`"));
        }
    }
    if !(0.0..=1.0).contains(&inp.style_strength) || !inp.style_strength.is_finite() {
        return bad_request("style_strength must be within [0.0, 1.0]");
    }

    let opts = SynthOptions {
        voice,
        speed,
        style: style_mix,
        style_strength: inp.style_strength,
        ..SynthOptions::default()
    };
    let result = tokio::task::spawn_blocking(move || {
        let p = pipeline.lock().unwrap_or_else(|e| e.into_inner());
        p.synthesize_wav(&text, &opts)
    })
    .await;

    match result {
        Ok(Ok(wav)) => (StatusCode::OK, [(header::CONTENT_TYPE, "audio/wav")], wav).into_response(),
        Ok(Err(e)) => {
            let msg = e.to_string();
            error!(error = %msg, "synthesis failed");
            let status = if msg.contains("empty") || msg.contains("speed") || msg.contains("unknown voice") || msg.contains("invalid speed markup") {
                StatusCode::BAD_REQUEST
            } else {
                StatusCode::INTERNAL_SERVER_ERROR
            };
            (status, Json(serde_json::json!({"error":"synthesis failed", "detail": msg}))).into_response()
        }
        Err(e) => {
            error!(error = %e, "synthesis task panicked");
            (StatusCode::INTERNAL_SERVER_ERROR, Json(serde_json::json!({"error":"internal error"}))).into_response()
        }
    }
}

async fn get_stress_user(State(state): State<AppState>) -> Response {
    let (entries, text) = {
        let p = state.pipeline.lock().unwrap_or_else(|e| e.into_inner());
        (p.stress_user_len(), p.stress_user_text())
    };
    (
        StatusCode::OK,
        Json(StressUserOut { path: state.model.stress_user.clone(), entries, text }),
    )
        .into_response()
}

async fn put_stress_user(State(state): State<AppState>, Json(inp): Json<StressUserPayload>) -> Response {
    let Some(path_str) = state.model.stress_user.clone() else {
        return bad_request("stress_user path is not configured (--stress-user / LILSTUDIO_STRESS_USER)");
    };
    let path = PathBuf::from(&path_str);
    if let Err(msg) = validate_stress_user_text(&inp.text) {
        return bad_request(msg);
    }
    let user = lilstudio_pipeline::StressUser::from_str(&inp.text);
    let text = user.to_file_text();
    if let Err(e) = write_stress_user_file(&path, &text) {
        return internal_error("failed to write stress_user", &e.to_string());
    }
    let entries = user.len();
    {
        let mut p = state.pipeline.lock().unwrap_or_else(|e| e.into_inner());
        p.set_stress_user(user);
    }
    (
        StatusCode::OK,
        Json(StressUserOut { path: Some(path_str), entries, text }),
    )
        .into_response()
}

/// Атомарний запис `stress_user.txt`, щоб паралельний синтез не бачив частковий файл.
pub(crate) fn write_stress_user_file(path: &Path, text: &str) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let tmp = path.with_extension("txt.tmp");
    std::fs::write(&tmp, text)?;
    std::fs::rename(&tmp, path)?;
    Ok(())
}

/// Повернути помилку, якщо рядок виглядає як запис наголосу, але не містить мітки.
pub(crate) fn validate_stress_user_text(text: &str) -> std::result::Result<(), &'static str> {
    if text.len() > 1_000_000 {
        return Err("stress_user text too large (max 1 MB)");
    }
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let raw = line.split('#').next().unwrap_or(line).trim();
        if raw.chars().count() > 128 {
            return Err("invalid stress_user line: word too long (max 128 chars)");
        }
        if !raw.contains('+')
            && !raw.contains('\u{0301}')
            && !raw.contains('´')
            && !raw.contains('ˈ')
        {
            return Err("invalid stress_user line: missing stress mark (expected `ка+ва`)");
        }
    }
    Ok(())
}

fn internal_error(error: &str, detail: &str) -> Response {
    (
        StatusCode::INTERNAL_SERVER_ERROR,
        Json(serde_json::json!({ "error": error, "detail": detail })),
    )
        .into_response()
}

fn bad_request(msg: &str) -> Response {
    (StatusCode::BAD_REQUEST, Json(serde_json::json!({"error": msg}))).into_response()
}

async fn static_htmx() -> Response {
    (
        StatusCode::OK,
        [(header::CONTENT_TYPE, "application/javascript; charset=utf-8")],
        ui::HTMX_JS,
    )
        .into_response()
}

async fn static_css() -> Response {
    (
        StatusCode::OK,
        [(header::CONTENT_TYPE, "text/css; charset=utf-8")],
        ui::STUDIO_CSS,
    )
        .into_response()
}


struct ResolvedPaths {
    tts_dir: PathBuf,
    normalizer_dir: Option<PathBuf>,
    stressor_dir: Option<PathBuf>,
    stress_trie: Option<PathBuf>,
}

fn resolve_paths(args: &Args) -> Result<ResolvedPaths> {
    let models = args.models_dir.clone();
    let tts_dir = args.tts_dir.clone()
        .or_else(|| models.as_ref().map(|m| pick_existing(m, &["liltts", "tts", "."])))
        .context("provide --tts-dir or --models-dir")?;
    if !tts_dir.join("model.onnx").is_file() {
        anyhow::bail!("TTS dir {} does not contain model.onnx", tts_dir.display());
    }
    let normalizer_dir = args.normalizer_dir.clone().or_else(|| {
        models.as_ref().and_then(|m| pick_existing_opt(m, &["lilnormalizer-uk/onnx", "lilnormalizer-uk", "normalizer/onnx", "normalizer"]))
    });
    let stressor_dir = args.stressor_dir.clone().or_else(|| {
        models.as_ref().and_then(|m| pick_existing_opt(m, &["lilstressor-uk", "stressor"]))
    });
    let stress_trie = args.stress_trie.clone().or_else(|| {
        models.as_ref().and_then(|m| pick_existing_file_opt(m, &["stress.trie", "ukrainian_word_stress/data/stress.trie"]))
    }).or_else(find_system_stress_trie);
    Ok(ResolvedPaths { tts_dir, normalizer_dir, stressor_dir, stress_trie })
}

fn pick_existing(root: &Path, candidates: &[&str]) -> PathBuf {
    for c in candidates {
        let p = if *c == "." { root.to_path_buf() } else { root.join(c) };
        if p.exists() { return p; }
    }
    root.to_path_buf()
}

fn pick_existing_opt(root: &Path, candidates: &[&str]) -> Option<PathBuf> {
    for c in candidates {
        let p = root.join(c);
        if p.exists() { return Some(p); }
    }
    None
}

fn pick_existing_file_opt(root: &Path, candidates: &[&str]) -> Option<PathBuf> {
    for c in candidates {
        let p = root.join(c);
        if p.is_file() { return Some(p); }
    }
    None
}

fn find_system_stress_trie() -> Option<PathBuf> {
    let candidates = [
        "/usr/share/ukrainian-word-stress/stress.trie",
        "/usr/local/share/ukrainian-word-stress/stress.trie",
    ];
    for c in candidates {
        let p = PathBuf::from(c);
        if p.is_file() { return Some(p); }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_threads_is_about_80_percent_of_cpus() {
        let cpus = std::thread::available_parallelism().unwrap().get() as f64;
        let t = default_threads() as f64;
        assert!(t >= 1.0);
        assert!((t - cpus * 0.8).abs() <= 1.0, "threads={t} cpus={cpus}");
    }
}
