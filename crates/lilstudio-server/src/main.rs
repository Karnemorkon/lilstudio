use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use anyhow::Context;
use axum::{
    extract::State,
    http::{header, StatusCode},
    response::{IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use clap::Parser;
use lilstudio_pipeline::{Pipeline, SynthOptions};
use serde::{Deserialize, Serialize};
use tower_http::cors::{Any, CorsLayer};
use tracing::{error, info};

#[derive(Parser, Debug)]
#[command(name = "lilstudio-server", version, about = "Minimal LilStudio TTS server")]
struct Args {
    /// HTTP listen address
    #[arg(long, env = "LILSTUDIO_HTTP_ADDR", default_value = "127.0.0.1:8010")]
    http_addr: SocketAddr,

    /// Directory containing liltts model files (model.onnx + model.json)
    #[arg(long, env = "LILSTUDIO_TTS_DIR")]
    tts_dir: PathBuf,

    /// Directory containing lilnormalizer-uk ONNX files (config.json + *.onnx)
    #[arg(long, env = "LILSTUDIO_NORMALIZER_DIR")]
    normalizer_dir: Option<PathBuf>,

    /// Directory containing lilstressor-uk model files (model.onnx + config.json)
    #[arg(long, env = "LILSTUDIO_STRESSOR_DIR")]
    stressor_dir: Option<PathBuf>,

    /// Path to stress.trie (Ukrainian word-stress dictionary)
    #[arg(long, env = "LILSTUDIO_STRESS_TRIE")]
    stress_trie: Option<PathBuf>,

    /// Optional stress_user.txt with manual stress overrides (format: ка+ва)
    #[arg(long, env = "LILSTUDIO_STRESS_USER")]
    stress_user: Option<PathBuf>,

    /// Max input chars (0 = unlimited)
    #[arg(long, env = "LILSTUDIO_MAX_CHARS", default_value_t = 2000)]
    max_chars: usize,

    /// ONNX intra-op threads
    #[arg(long, env = "LILSTUDIO_THREADS", default_value_t = 4)]
    threads: i16,
}

#[derive(Clone)]
struct AppState {
    pipeline: Arc<Mutex<Pipeline>>,
    default_voice: String,
    max_chars: usize,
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
}

fn default_format() -> String {
    "wav".into()
}
fn default_speed() -> f32 {
    1.0
}

#[derive(Serialize)]
struct HealthOut {
    status: &'static str,
    engine: &'static str,
    voices: usize,
    sample_rate: u32,
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "lilstudio_server=info,tower_http=info".into()),
        )
        .init();
    let args = Args::parse();

    info!("loading models...");
    let mut pipeline = Pipeline::open(
        &args.tts_dir,
        args.normalizer_dir.as_ref(),
        args.stressor_dir.as_ref(),
        args.stress_trie.as_ref(),
        args.threads,
    )
    .context("failed to load pipeline")?;
    if let Some(path) = &args.stress_user {
        pipeline.load_stress_user(path).with_context(|| format!("load stress_user {}", path.display()))?;
        info!(path = %path.display(), "loaded stress_user");
    }
    let voices = pipeline.tts().meta.voices.clone();
    let sample_rate = pipeline.tts().meta.sample_rate;
    let default_voice = voices.first().cloned().unwrap_or_else(|| "Siren".into());
    info!(voices = voices.len(), sample_rate, default_voice = %default_voice, "pipeline ready");

    let state = AppState {
        pipeline: Arc::new(Mutex::new(pipeline)),
        default_voice: default_voice.clone(),
        max_chars: args.max_chars,
    };

    let app = Router::new()
        .route("/healthz", get(healthz))
        .route("/api/voices", get(list_voices))
        .route("/v1/audio/speech", post(speech))
        .layer(
            CorsLayer::new()
                .allow_origin(Any)
                .allow_methods(Any)
                .allow_headers(Any),
        )
        .with_state(state);

    info!(addr = %args.http_addr, "listening");
    let listener = tokio::net::TcpListener::bind(args.http_addr).await?;
    axum::serve(listener, app).await?;
    Ok(())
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
    })
}

async fn list_voices(State(state): State<AppState>) -> Json<serde_json::Value> {
    let (voices, default) = {
        let p = state.pipeline.lock().unwrap_or_else(|e| e.into_inner());
        (p.tts().meta.voices.clone(), state.default_voice.clone())
    };
    Json(serde_json::json!({ "voices": voices, "default": default }))
}

async fn speech(State(state): State<AppState>, Json(inp): Json<SpeechIn>) -> Response {
    let mut text = inp.input.trim().to_string();
    if text.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({"error":"empty input"})),
        )
            .into_response();
    }
    if state.max_chars > 0 && text.chars().count() > state.max_chars {
        text = text.chars().take(state.max_chars).collect();
    }
    if inp.response_format != "wav" {
        return (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({"error":"only response_format=wav is supported"})),
        )
            .into_response();
    }
    let voice = inp.voice.unwrap_or_else(|| state.default_voice.clone());
    let speed = if inp.speed.is_finite() && inp.speed > 0.0 { inp.speed } else { 1.0 };
    let opts = SynthOptions {
        voice,
        speed: speed.clamp(0.25, 4.0),
        ..SynthOptions::default()
    };

    let pipeline = state.pipeline.clone();
    let result = tokio::task::spawn_blocking(move || {
        let p = pipeline.lock().unwrap_or_else(|e| e.into_inner());
        p.synthesize_wav(&text, &opts)
    })
    .await;

    match result {
        Ok(Ok(wav)) => (
            StatusCode::OK,
            [(header::CONTENT_TYPE, "audio/wav")],
            wav,
        )
            .into_response(),
        Ok(Err(e)) => {
            error!(error = %e, "synthesis failed");
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(serde_json::json!({"error":"synthesis failed", "detail": e.to_string()})),
            )
                .into_response()
        }
        Err(e) => {
            error!(error = %e, "synthesis task panicked");
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(serde_json::json!({"error":"internal error"})),
            )
                .into_response()
        }
    }
}
