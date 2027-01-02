//! Нативний десктопний клієнт LilStudio (`egui`) з вбудованим локальним сервером.
//!
//! За замовчуванням запускає `lilstudio-server` усередині процесу у фоновому
//! потоці на `127.0.0.1:0` (вільний порт) і працює як тонкий HTTP-клієнт.
//! Опційно `--remote-url` дозволяє підключитися до віддаленого сервера.
//!
//! Без WebKit, Node.js, React чи Python у рантаймі.

use std::net::SocketAddr;
use std::sync::mpsc;
use std::time::Duration;

use anyhow::{bail, Context, Result};
use clap::Parser;
use eframe::egui;
use lilstudio_server::Args as ServerArgs;

mod client;

#[derive(Parser, Debug)]
#[command(name = "lilstudio-desktop", version, about = "LilStudio desktop studio")]
struct Cli {
    /// Root models dir (auto-discovery)
    #[arg(long, env = "LILSTUDIO_MODELS_DIR")]
    models_dir: Option<std::path::PathBuf>,
    /// Directory containing liltts model files
    #[arg(long, env = "LILSTUDIO_TTS_DIR")]
    tts_dir: Option<std::path::PathBuf>,
    /// Path to stress.trie
    #[arg(long, env = "LILSTUDIO_STRESS_TRIE")]
    stress_trie: Option<std::path::PathBuf>,
    /// Path to stress_user.txt
    #[arg(long, env = "LILSTUDIO_STRESS_USER")]
    stress_user: Option<std::path::PathBuf>,
    /// ONNX intra-op threads (за замовчуванням ~80% логічних ядер)
    #[arg(long, env = "LILSTUDIO_THREADS", default_value_t = lilstudio_server::default_threads())]
    threads: i16,
    /// Підключитися до вже запущеного сервера замість вбудованого
    #[arg(long, env = "LILSTUDIO_REMOTE_URL")]
    remote_url: Option<String>,
    /// Адреса вбудованого сервера (за замовчуванням 127.0.0.1:0 — вільний порт)
    #[arg(long, env = "LILSTUDIO_HTTP_ADDR", default_value = "127.0.0.1:0")]
    http_addr: SocketAddr,
}

/// Запустити вбудований `lilstudio-server` у фоновому тоці й повернути фактичну адресу.
fn spawn_embedded_server(args: ServerArgs) -> Result<SocketAddr> {
    let (tx, rx) = mpsc::channel::<Result<SocketAddr>>();
    std::thread::spawn(move || {
        let rt = match tokio::runtime::Builder::new_multi_thread().enable_all().build() {
            Ok(rt) => rt,
            Err(e) => {
                let _ = tx.send(Err(e.into()));
                return;
            }
        };
        rt.block_on(async move {
            let listener = match tokio::net::TcpListener::bind(args.http_addr).await {
                Ok(l) => l,
                Err(e) => {
                    let _ = tx.send(Err(e.into()));
                    return;
                }
            };
            let addr = match listener.local_addr() {
                Ok(a) => a,
                Err(e) => {
                    let _ = tx.send(Err(e.into()));
                    return;
                }
            };
            if tx.send(Ok(addr)).is_err() {
                return;
            }
            if let Err(e) = lilstudio_server::serve(args, listener).await {
                tracing::error!(error = %e, "embedded server stopped");
            }
        });
    });
    rx.recv_timeout(Duration::from_secs(15))
        .context("embedded server startup timed out")?
        .context("embedded server failed to bind")
}

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "lilstudio_desktop=info,lilstudio_server=info".into()),
        )
        .init();
    let cli = Cli::parse();

    let base_url = match cli.remote_url {
        Some(url) => url.trim_end_matches('/').to_string(),
        None => {
            let server_args = ServerArgs {
                http_addr: cli.http_addr,
                models_dir: cli.models_dir,
                tts_dir: cli.tts_dir,
                normalizer_dir: None,
                stressor_dir: None,
                stress_trie: cli.stress_trie,
                stress_user: cli.stress_user,
                max_chars: 2000,
                max_body_bytes: 262144,
                threads: cli.threads,
                projects_dir: None,
                asr_model_dir: None,
                asr_model_name: "sherpa-onnx-gigaam-ukrainian-ctc-int8".into(),
                asr_model_license: "MIT".into(),
            };
            let addr = spawn_embedded_server(server_args)?;
            tracing::info!(%addr, "embedded local server ready");
            format!("http://{addr}")
        }
    };

    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("LilStudio — українська емоційна студія")
            .with_inner_size([1100.0, 780.0]),
        ..Default::default()
    };
    eframe::run_native(
        "LilStudio",
        options,
        Box::new(move |_cc| Ok(Box::new(client::StudioApp::new(base_url.clone())))),
    )
    .map_err(|e| anyhow::anyhow!("eframe: {e}"))?;
    Ok(())
}

/// Перевірка доступності сервера (використовується в smoke-тестах клієнта).
pub fn check_health(base_url: &str) -> Result<String> {
    let body = ureq::get(&format!("{base_url}/healthz"))
        .timeout(Duration::from_secs(10))
        .call()
        .context("healthz request")?
        .into_string()
        .context("healthz body")?;
    if !body.contains("\"ok\"") {
        bail!("unexpected healthz response: {body}");
    }
    Ok(body)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Read;

    #[test]
    fn embedded_server_health_and_synth() {
        let Ok(models_dir) = std::env::var("LILSTUDIO_MODELS_DIR") else {
            eprintln!("skip: LILSTUDIO_MODELS_DIR not set");
            return;
        };
        let args = ServerArgs {
            http_addr: "127.0.0.1:0".parse().unwrap(),
            models_dir: Some(models_dir.into()),
            tts_dir: None,
            normalizer_dir: None,
            stressor_dir: None,
            stress_trie: std::env::var("LILSTUDIO_STRESS_TRIE").ok().map(Into::into),
            stress_user: None,
            max_chars: 2000,
            max_body_bytes: 262144,
            threads: 2,
            projects_dir: None,
            asr_model_dir: None,
            asr_model_name: "sherpa-onnx-gigaam-ukrainian-ctc-int8".into(),
            asr_model_license: "MIT".into(),
        };
        let addr = spawn_embedded_server(args).unwrap();
        let base = format!("http://{addr}");
        let health = check_health(&base).unwrap();
        assert!(health.contains("lilstudio-onnx"), "{health}");

        let voices: serde_json::Value = ureq::get(&format!("{base}/api/voices"))
            .call().unwrap().into_json().unwrap();
        assert!(voices["voices"].as_array().unwrap().len() >= 2);

        let payload = serde_json::json!({"input": "Привіт! Замок на горі.", "voice": "Boyd", "style": "радість:0.7"});
        let mut wav = Vec::new();
        ureq::post(&format!("{base}/v1/audio/speech"))
            .set("Content-Type", "application/json")
            .send_json(&payload)
            .unwrap()
            .into_reader()
            .read_to_end(&mut wav)
            .unwrap();
        assert_eq!(&wav[0..4], b"RIFF");
        assert!(wav.len() > 1000);
        eprintln!("desktop embedded server ok at {addr}, wav={} bytes", wav.len());
    }
}
