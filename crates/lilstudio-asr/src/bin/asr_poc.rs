//! PoC-клієнт Back-ASR для реальних українських моделей через `sherpa-onnx`.
//!
//! ```bash
//! cargo run -p lilstudio-asr --features sherpa --bin lilstudio-asr-poc -- \
//!   --model-dir /tmp/lilstudio-asr-models/gigaam-uk-ctc-int8 \
//!   --cases /tmp/lilstudio-asr-models/cases.json \
//!   --report /tmp/lilstudio-asr-models/report.json
//! ```
//!
//! `cases.json`: `[{"wav":"/path/to/1.wav","text":"еталонний текст"}]`.

use std::path::PathBuf;

use anyhow::{Context, Result};
use lilstudio_asr::sherpa::SherpaAsr;
use lilstudio_asr::{cer, wer, AsrReport, AsrResult};
use serde::Deserialize;

#[derive(Debug, Deserialize)]
struct Case {
    wav: PathBuf,
    text: String,
}

fn arg(flags: &[String], key: &str) -> Option<String> {
    flags.iter().position(|a| a == key).and_then(|i| flags.get(i + 1)).cloned()
}

fn peak_rss_mb() -> Option<f64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let line = status.lines().find(|l| l.starts_with("VmHWM:"))?;
    let kb: f64 = line.split_whitespace().nth(1)?.parse().ok()?;
    Some(kb / 1024.0)
}

fn main() -> Result<()> {
    let flags: Vec<String> = std::env::args().collect();
    let model_dir = PathBuf::from(arg(&flags, "--model-dir").context("--model-dir is required")?);
    let name = arg(&flags, "--name").unwrap_or_else(|| "gigaam-uk-ctc-int8".into());
    let license = arg(&flags, "--license").unwrap_or_else(|| "MIT".into());
    let threads = arg(&flags, "--threads")
        .unwrap_or_else(|| "2".into())
        .parse::<i32>()?;
    let asr = SherpaAsr::open_nemo_ctc(&model_dir, &name, &license, threads)?;
    eprintln!("loaded ASR: {} ({}, {:.1} MB)", asr.card.name, asr.card.license, asr.card.size_mb);

    if let Some(wav) = arg(&flags, "--wav") {
        let res = asr.transcribe_wav(&wav)?;
        println!("{}\t{:.2}s\trtf={:.3}", res.text, res.audio_seconds, res.rtf);
        return Ok(());
    }

    let cases_path = PathBuf::from(arg(&flags, "--cases").context("--cases or --wav is required")?);
    let cases: Vec<Case> = serde_json::from_str(&std::fs::read_to_string(&cases_path)?)?;
    let mut results = Vec::with_capacity(cases.len());
    for case in &cases {
        let res: AsrResult = asr.transcribe_wav(&case.wav)?;
        let c = cer(&case.text, &res.text);
        let w = wer(&case.text, &res.text);
        println!(
            "{}\n  ref : {}\n  hyp : {}\n  CER={:.3} WER={:.3} audio={:.2}s rtf={:.3}",
            case.wav.display(), case.text, res.text, c, w, res.audio_seconds, res.rtf
        );
        results.push((case.text.clone(), res));
    }
    let report = AsrReport::from_results(
        &asr.card.name,
        &asr.card.license,
        asr.card.size_mb,
        &results,
        peak_rss_mb(),
    );
    println!(
        "\nSUMMARY model={} cases={} CER={:.3} WER={:.3} RTF={:.3} audio={:.2}s elapsed={:.2}s peak_rss={:?}MB",
        report.model, report.cases, report.mean_cer, report.mean_wer, report.rtf,
        report.audio_seconds, report.elapsed_seconds, report.peak_rss_mb
    );
    if let Some(out) = arg(&flags, "--report") {
        std::fs::write(&out, serde_json::to_string_pretty(&report)?)?;
        eprintln!("wrote report to {out}");
    }
    Ok(())
}
