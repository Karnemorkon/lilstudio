//! Бінарник LilStudio TTS-сервера.

use clap::Parser;
use lilstudio_server::{bind_and_serve, Args};

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "lilstudio_server=info,tower_http=info".into()),
        )
        .init();
    bind_and_serve(Args::parse()).await
}
