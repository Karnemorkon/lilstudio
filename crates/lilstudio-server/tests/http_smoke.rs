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

#[test]
fn studio_editor_smoke() {
    let Ok(models_dir) = std::env::var("LILSTUDIO_MODELS_DIR") else {
        eprintln!("skip: LILSTUDIO_MODELS_DIR not set");
        return;
    };
    let tmp = std::env::temp_dir().join(format!("lilstudio-studio-test-{}", std::process::id()));
    let projects_dir = tmp.join("projects");
    let stress_user = tmp.join("stress_user.txt");
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&projects_dir).unwrap();

    let port = free_port();
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_lilstudio-server"));
    cmd.arg("--http-addr").arg(format!("127.0.0.1:{port}"))
        .arg("--models-dir").arg(&models_dir)
        .arg("--stress-user").arg(&stress_user)
        .arg("--projects-dir").arg(&projects_dir)
        .arg("--threads").arg("2")
        .stdout(Stdio::null())
        .stderr(Stdio::piped());
    if let Ok(trie) = std::env::var("LILSTUDIO_STRESS_TRIE") {
        cmd.arg("--stress-trie").arg(trie);
    }
    let _guard = ServerGuard(cmd.spawn().expect("spawn lilstudio-server"));
    assert_eq!(wait_health(port).status, 200);

    let ct = "application/x-www-form-urlencoded";
    let post = |path: &str, pairs: &[(&str, &str)]| {
        eprintln!("POST {path}");
        let body = form_encode(pairs);
        let resp = http_ct("POST", path, Some(&body), ct, port);
        assert_eq!(resp.status, 200, "{path}: {}", String::from_utf8_lossy(&resp.body));
        String::from_utf8_lossy(&resp.body).into_owned()
    };
    let audio_id = |html: &str, prefix: &str| -> String {
        html.split(prefix).nth(1)
            .and_then(|s| s.split('"').next())
            .expect("audio/export id in html")
            .to_string()
    };

    // 1. Початкова сторінка редактора: три панелі, SSE, атрибуція
    let page = http("GET", "/ui/studio", None, port);
    assert_eq!(page.status, 200);
    let html = String::from_utf8_lossy(&page.body);
    assert!(html.contains("Глави та ролі"));
    assert!(html.contains("Репліки"));
    assert!(html.contains("Інспектор і експорт"));
    assert!(html.contains("EventSource('/ui/studio/events')"));
    assert!(html.contains("CC BY 4.0"));
    assert!(html.contains("/static/htmx.min.js"));

    // 2. SSE потік прогресу
    let mut sse = TcpStream::connect(("127.0.0.1", port)).unwrap();
    sse.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    sse.write_all(b"GET /ui/studio/events HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n").unwrap();
    let mut sse_buf = [0u8; 2048];
    let n = sse.read(&mut sse_buf).unwrap();
    let sse_head = String::from_utf8_lossy(&sse_buf[..n]);
    assert!(sse_head.contains("text/event-stream"));
    drop(sse);

    // 3. Імпорт тексту з двома главами та ролями
    let text = "# Розділ 1\nІван: Привіт! Замок на горі.\n[Марія] Добре, дякую.\n## Розділ 2\nОстанній рядок.";
    let imported = post("/ui/studio/import", &[("title", "Тестова книга"), ("text", text)]);
    assert!(imported.contains("Тестова книга"));
    assert!(imported.contains("Розділ 1"));
    assert!(imported.contains("Розділ 2"));
    assert!(imported.contains("Іван"));
    assert!(imported.contains("Марія"));
    assert!(imported.contains("тейків: 0"));
    assert!(imported.contains("Імпортовано «Тестова книга»"));

    // 4. Роль -> голос, вибір і збереження репліки зі стилем
    let role_html = post("/ui/studio/role", &[("name", "Іван"), ("voice", "Boyd")]);
    assert!(role_html.contains("Роль «Іван» оновлено"));
    let saved = post("/ui/studio/line/save", &[
        ("id", "1"),
        ("text", "Привіт! Замок на горі."),
        ("role", "Іван"),
        ("voice", ""),
        ("style", "радість:0.7"),
        ("speed", "0.9"),
    ]);
    assert!(saved.contains("Репліку оновлено"));
    assert!(saved.contains("радість:0.7"));

    // «У словник»: додати ручний наголос
    let stress_html = post("/ui/studio/line/save", &[
        ("id", "1"), ("text", ""), ("add_stress_word", "замок"), ("stress_pos", "3"),
    ]);
    assert!(stress_html.contains("Додано «замо+к»"));
    assert!(std::fs::read_to_string(&stress_user).unwrap().contains("замо\u{02C8}к"));

    // 5. Вибір репліки + A/B тейки
    let sel = post("/ui/studio/line/select", &[("id", "1")]);
    assert!(sel.contains("Репліка #1"));
    let take1 = post("/ui/studio/line/render", &[("id", "1")]);
    let id1 = audio_id(&take1, "src=\"/ui/audio/");
    let wav1 = http("GET", &format!("/ui/audio/{id1}"), None, port);
    assert_eq!(&wav1.body[0..4], b"RIFF");
    let take2 = post("/ui/studio/line/render", &[("id", "1")]);
    let id2 = audio_id(&take2, "src=\"/ui/audio/");
    assert_ne!(id1, id2);
    assert!(take2.contains("тейків: 2"));

    // 6. Перемикання глав, збірка глави й експорт
    let ch2 = post("/ui/studio/chapter", &[("index", "1")]);
    assert!(ch2.contains("Глава 2"));
    let ch1 = post("/ui/studio/chapter", &[("index", "0")]);
    assert!(ch1.contains("Глава 1"));
    assert!(ch1.contains("радість:0.7"), "правки репліки мають зберігатись при перемиканні глав");
    assert!(ch1.contains("value=\"0.9\""));
    let chapter = post("/ui/studio/chapter/render", &[]);
    let chapter_section = chapter.split("Зібрати главу").nth(1).expect("chapter render button");
    let chapter_id = audio_id(chapter_section, "src=\"/ui/audio/");
    assert_eq!(&http("GET", &format!("/ui/audio/{chapter_id}"), None, port).body[0..4], b"RIFF");

    let exported = post("/ui/studio/export", &[("format", "wav")]);
    let dl = exported.split("/ui/studio/download/").nth(1).and_then(|s| s.split('"').next()).unwrap().to_string();
    let file = http("GET", &format!("/ui/studio/download/{dl}"), None, port);
    assert_eq!(&file.body[0..4], b"RIFF");
    let exported_mp3 = post("/ui/studio/export", &[("format", "mp3")]);
    assert!(exported_mp3.contains(".mp3"));
    let dl_mp3 = exported_mp3.split("/ui/studio/download/").nth(1).and_then(|s| s.split('"').next()).unwrap().to_string();
    let mp3 = http("GET", &format!("/ui/studio/download/{dl_mp3}"), None, port);
    assert!(mp3.body.len() > 1000);
    assert_eq!(http("GET", "/ui/studio/download/missing", None, port).status, 404);

    // 7. Збереження .speechproj та повторний імпорт
    let saved_proj = post("/ui/studio/save", &[]);
    assert!(saved_proj.contains("Проєкт збережено"));
    let proj_path = std::fs::read_dir(&projects_dir).unwrap()
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .find(|p| p.join("project.json").exists())
        .expect("saved project dir");
    let proj_json = std::fs::read_to_string(proj_path.join("project.json")).unwrap();
    let reimport = post("/ui/studio/import", &[("title", "Повторний імпорт"), ("text", &proj_json)]);
    assert!(reimport.contains("Повторний імпорт"));
    assert!(reimport.contains("Розділ 1"));

    eprintln!("studio_editor_smoke OK (wav/mp3 export, 2 A/B takes, .speechproj roundtrip)");
    let _ = std::fs::remove_dir_all(&tmp);
}

/// Жива перевірка QC-панелі з реальним sherpa-onnx ASR (`--features sherpa`).
#[cfg(feature = "sherpa")]
#[test]
fn studio_asr_qc_smoke() {
    let Ok(models_dir) = std::env::var("LILSTUDIO_MODELS_DIR") else {
        eprintln!("skip: LILSTUDIO_MODELS_DIR not set");
        return;
    };
    let Ok(asr_dir) = std::env::var("LILSTUDIO_ASR_MODEL_DIR") else {
        eprintln!("skip: LILSTUDIO_ASR_MODEL_DIR not set");
        return;
    };
    let port = free_port();
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_lilstudio-server"));
    cmd.arg("--http-addr").arg(format!("127.0.0.1:{port}"))
        .arg("--models-dir").arg(&models_dir)
        .arg("--asr-model-dir").arg(&asr_dir)
        .arg("--threads").arg("2")
        .stdout(Stdio::null())
        .stderr(Stdio::piped());
    if let Ok(trie) = std::env::var("LILSTUDIO_STRESS_TRIE") {
        cmd.arg("--stress-trie").arg(trie);
    }
    let _guard = ServerGuard(cmd.spawn().expect("spawn lilstudio-server"));
    let health = wait_health(port);
    assert_eq!(health.status, 200);
    let h: serde_json::Value = serde_json::from_slice(&health.body).unwrap();
    assert_eq!(h["asr_model"], "sherpa-onnx-gigaam-ukrainian-ctc-int8");

    let ct = "application/x-www-form-urlencoded";
    let post = |path: &str, pairs: &[(&str, &str)]| {
        let body = form_encode(pairs);
        let resp = http_ct("POST", path, Some(&body), ct, port);
        assert_eq!(resp.status, 200, "{path}: {}", String::from_utf8_lossy(&resp.body));
        String::from_utf8_lossy(&resp.body).into_owned()
    };
    let page = String::from_utf8_lossy(&http("GET", "/ui/studio", None, port).body).into_owned();
    assert!(page.contains("ASR QC: доступний, вимкнено"));

    post("/ui/studio/import", &[("title", "QC"), ("text", "Замок на горі.")]);
    post("/ui/studio/line/select", &[("id", "1")]);
    post("/ui/studio/line/render", &[("id", "1")]);
    // За замовчуванням ASR вимкнено — ручний запуск має бути відхилений.
    let disabled = http_ct("POST", "/ui/studio/qc", Some(&form_encode(&[("id", "1")])), ct, port);
    assert_eq!(disabled.status, 400);
    let toggled = post("/ui/studio/qc-toggle", &[("enabled", "1")]);
    assert!(toggled.contains("ASR QC увімкнено"));
    let qc = post("/ui/studio/qc", &[("id", "1")]);
    assert!(qc.contains("ASR QC · CER 0.000 · WER 0.000"), "{qc}");
    assert!(qc.contains("розпізнано: замок на горі"), "{qc}");
    eprintln!("studio_asr_qc_smoke OK (GigaAM CER/WER 0.000, opt-in toggle)");
}
