//! Живий HTTP smoke для `lilstudio-server` (реальні ONNX-моделі).
//!
//! Запуск на сервері з моделями:
//!   LILSTUDIO_MODELS_DIR=/root/liltts-service/models \
//!   LILSTUDIO_STRESS_TRIE=/root/liltts-service/.venv/lib/python3.13/site-packages/ukrainian_word_stress/data/stress.trie \
//!   cargo test -p lilstudio-server --test http_smoke -- --nocapture

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

fn form_encode(pairs: &[(&str, &str)]) -> String {
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    let mut out = String::new();
    for (i, (k, v)) in pairs.iter().enumerate() {
        if i > 0 { out.push('&'); }
        for (idx, s) in [k, v].iter().enumerate() {
            if idx > 0 { out.push('='); }
            for &b in s.as_bytes() {
                if b.is_ascii_alphanumeric() || b == b'-' || b == b'_' || b == b'.' || b == b'~' {
                    out.push(b as char);
                } else {
                    out.push('%');
                    out.push(HEX[(b >> 4) as usize] as char);
                    out.push(HEX[(b & 0xf) as usize] as char);
                }
            }
        }
    }
    out
}

fn free_port() -> u16 {
    let l = TcpListener::bind("127.0.0.1:0").unwrap();
    l.local_addr().unwrap().port()
}

struct HttpResp {
    status: u16,
    body: Vec<u8>,
}

fn http(method: &str, path: &str, body: Option<&str>, port: u16) -> HttpResp {
    http_ct(method, path, body, "application/json", port)
}

fn http_ct(method: &str, path: &str, body: Option<&str>, ct: &str, port: u16) -> HttpResp {
    let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(120))).unwrap();
    let payload = body.unwrap_or("");
    let req = format!(
        "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: {ct}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
        payload.len()
    );
    s.write_all(req.as_bytes()).unwrap();
    let mut raw = Vec::new();
    s.read_to_end(&mut raw).unwrap();
    let sep = raw.windows(4).position(|w| w == b"\r\n\r\n").unwrap();
    let head = String::from_utf8_lossy(&raw[..sep]).to_string();
    let status = head
        .lines()
        .next()
        .unwrap()
        .split_whitespace()
        .nth(1)
        .unwrap()
        .parse()
        .unwrap();
    let mut body = raw[sep + 4..].to_vec();
    // dilute chunked encoding if present (only JSON/small bodies expected chunk-free)
    if head.to_lowercase().contains("transfer-encoding: chunked") {
        let mut out = Vec::new();
        let mut i = 0;
        while i < body.len() {
            let eol = body[i..].windows(2).position(|w| w == b"\r\n").unwrap();
            let size = usize::from_str_radix(
                std::str::from_utf8(&body[i..i + eol]).unwrap().trim(),
                16,
            )
            .unwrap();
            i += eol + 2;
            if size == 0 {
                break;
            }
            out.extend_from_slice(&body[i..i + size]);
            i += size + 2;
        }
        body = out;
    }
    HttpResp { status, body }
}

struct ServerGuard(Child);
impl Drop for ServerGuard {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn wait_health(port: u16) -> HttpResp {
    let start = Instant::now();
    loop {
        if let Ok(mut s) = TcpStream::connect(("127.0.0.1", port)) {
            s.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
            let req = "GET /healthz HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n";
            if s.write_all(req.as_bytes()).is_ok() {
                let mut raw = Vec::new();
                if s.read_to_end(&mut raw).is_ok() && !raw.is_empty() {
                    let sep = raw.windows(4).position(|w| w == b"\r\n\r\n").unwrap();
                    let status = String::from_utf8_lossy(&raw[..sep])
                        .lines()
                        .next()
                        .unwrap()
                        .split_whitespace()
                        .nth(1)
                        .unwrap()
                        .parse()
                        .unwrap();
                    return HttpResp { status, body: raw[sep + 4..].to_vec() };
                }
            }
        }
        assert!(start.elapsed() < Duration::from_secs(60), "server did not start");
        std::thread::sleep(Duration::from_millis(250));
    }
}

#[test]
fn http_mvp_smoke() {
    let Ok(models_dir) = std::env::var("LILSTUDIO_MODELS_DIR") else {
        eprintln!("skip: LILSTUDIO_MODELS_DIR not set");
        return;
    };
    let stress_user = std::env::temp_dir().join(format!(
        "lilstudio-stress-user-{}.txt",
        std::process::id()
    ));
    let _ = std::fs::remove_file(&stress_user);
    let port = free_port();
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_lilstudio-server"));
    cmd.arg("--http-addr")
        .arg(format!("127.0.0.1:{port}"))
        .arg("--models-dir")
        .arg(&models_dir)
        .arg("--stress-user")
        .arg(&stress_user)
        .arg("--threads")
        .arg("2")
        .stdout(Stdio::null())
        .stderr(Stdio::piped());
    if let Ok(trie) = std::env::var("LILSTUDIO_STRESS_TRIE") {
        cmd.arg("--stress-trie").arg(trie);
    }
    let child = cmd.spawn().expect("spawn lilstudio-server");
    let _guard = ServerGuard(child);

    let health = wait_health(port);
    assert_eq!(health.status, 200);
    let h: serde_json::Value = serde_json::from_slice(&health.body).unwrap();
    assert_eq!(h["engine"], "lilstudio-onnx");
    assert_eq!(h["voices"], 19);
    assert_eq!(h["sample_rate"], 24000);
    assert_eq!(h["model"]["normalizer"], true);
    assert_eq!(h["model"]["stressor"], true);
    assert_eq!(h["model"]["trie"], true);

    let voices = http("GET", "/api/voices", None, port);
    assert_eq!(voices.status, 200);
    let v: serde_json::Value = serde_json::from_slice(&voices.body).unwrap();
    assert_eq!(v["voices"].as_array().unwrap().len(), 19);

    let model = http("GET", "/api/model", None, port);
    assert_eq!(model.status, 200);
    let m: serde_json::Value = serde_json::from_slice(&model.body).unwrap();
    assert!(m["tts_dir"].as_str().unwrap().contains("liltts"));

    // GET stress-user (порожній), PUT з валідним записом, GET назад
    let su = http("GET", "/api/stress-user", None, port);
    assert_eq!(su.status, 200);
    let su0: serde_json::Value = serde_json::from_slice(&su.body).unwrap();
    assert_eq!(su0["entries"], 0);

    let bad = http("PUT", "/api/stress-user", Some(r#"{"text":"кава"}"#), port);
    assert_eq!(bad.status, 400);

    let put = http("PUT", "/api/stress-user", Some(r#"{"text":"ка+ва\nЗамо́к\n"}"#), port);
    assert_eq!(put.status, 200);
    let su1: serde_json::Value = serde_json::from_slice(&put.body).unwrap();
    assert_eq!(su1["entries"], 2);
    assert_eq!(std::fs::read_to_string(&stress_user).unwrap(), su1["text"].as_str().unwrap());

    // Валідація API
    assert_eq!(http("POST", "/v1/audio/speech", Some(r#"{"input":""}"#), port).status, 400);
    assert_eq!(
        http("POST", "/v1/audio/speech", Some(r#"{"input":"Привіт","response_format":"mp3"}"#), port).status,
        400
    );
    assert_eq!(
        http("POST", "/v1/audio/speech", Some(r#"{"input":"Привіт","voice":"НемаєТакогоГолосу"}"#), port).status,
        400
    );
    assert_eq!(
        http("POST", "/v1/audio/speech", Some(r#"{"input":"Привіт","speed":9.0}"#), port).status,
        400
    );
    assert_eq!(
        http("POST", "/v1/audio/speech", Some(r#"{"input":"Привіт","style":"невідомий:0.5"}"#), port).status,
        400
    );
    assert_eq!(
        http("POST", "/v1/audio/speech", Some(r#"{"input":"Привіт","style_strength":2.0}"#), port).status,
        400
    );
    let long = format!(r#"{{"input":"{}"}}"#, "а".repeat(2001));
    assert_eq!(http("POST", "/v1/audio/speech", Some(&long), port).status, 400);

    // Синтез
    let speech = http(
        "POST",
        "/v1/audio/speech",
        Some(r#"{"input":"Привіт! Замок на горі. [speed=0.8]Повільніше.[/speed]","voice":"Boyd","response_format":"wav"}"#),
        port,
    );
    assert_eq!(speech.status, 200);
    assert!(speech.body.len() > 1000);
    assert_eq!(&speech.body[0..4], b"RIFF");
    assert_eq!(&speech.body[8..12], b"WAVE");
    let secs = (speech.body.len() - 44) as f32 / 48000.0;
    eprintln!("http_smoke wav seconds={secs:.2}, stress_user entries={}", su1["entries"]);
    assert!(secs > 1.0);

    let styled = http(
        "POST",
        "/v1/audio/speech",
        Some(r#"{"input":"Привіт! Як справи?","voice":"Boyd","style":"радість:0.8,шепіт:0.3","style_strength":0.9}"#),
        port,
    );
    assert_eq!(styled.status, 200, "{}", String::from_utf8_lossy(&styled.body));
    assert_eq!(&styled.body[0..4], b"RIFF");

    // Web-студія: Askama + htmx (вбудовані ассети, без Node/CDN)
    let page = http("GET", "/", None, port);
    assert_eq!(page.status, 200);
    let html = String::from_utf8_lossy(&page.body);
    assert!(html.contains("LilStudio"));
    assert!(html.contains("hx-post=\"/ui/synthesize\""));
    assert!(html.contains("/static/htmx.min.js"));
    assert!(html.contains("Синтез мовлення"));

    let htmx = http("GET", "/static/htmx.min.js", None, port);
    assert_eq!(htmx.status, 200);
    assert!(String::from_utf8_lossy(&htmx.body).contains("htmx"));
    let css = http("GET", "/static/studio.css", None, port);
    assert_eq!(css.status, 200);
    assert!(String::from_utf8_lossy(&css.body).contains("--accent"));

    let form = form_encode(&[
        ("input", "Привіт! Замок на горі."),
        ("voice", "Boyd"),
        ("style", "happy"),
        ("style_strength", "0.8"),
        ("speed", "1.0"),
        ("pitch_shift", "0"),
        ("pitch_range", "1.0"),
    ]);
    let ui_res = http_ct("POST", "/ui/synthesize", Some(&form), "application/x-www-form-urlencoded", port);
    assert_eq!(ui_res.status, 200, "{}", String::from_utf8_lossy(&ui_res.body));
    let ui_html = String::from_utf8_lossy(&ui_res.body);
    assert!(ui_html.contains("<audio"));
    let id = ui_html
        .split("src=\"/ui/audio/")
        .nth(1)
        .and_then(|s| s.split('"').next())
        .expect("audio id in result partial");
    let ui_wav = http("GET", &format!("/ui/audio/{id}"), None, port);
    assert_eq!(ui_wav.status, 200);
    assert_eq!(&ui_wav.body[0..4], b"RIFF");
    assert_eq!(http("GET", "/ui/audio/does-not-exist", None, port).status, 404);

    let su_form = form_encode(&[("text", "ка+ва\n")]);
    let ui_su = http_ct("PUT", "/ui/stress-user", Some(&su_form), "application/x-www-form-urlencoded", port);
    assert_eq!(ui_su.status, 200);
    let ui_su_html = String::from_utf8_lossy(&ui_su.body);
    assert!(ui_su_html.contains("Збережено"));
    assert!(ui_su_html.contains("Записи: <b>1</b>"));

    let _ = std::fs::remove_file(&stress_user);
}
