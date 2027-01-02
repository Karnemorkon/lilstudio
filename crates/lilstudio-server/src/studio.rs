//! Трипанельний редактор проєкту LilStudio: глави/ролі · репліки · інспектор.
//!
//! Працює поверх `lilstudio-core` (`.speechproj`, рендер) і `lilstudio-export`,
//! використовує Askama + htmx + SSE для прогресу, без Node.js/CDN/Python.

use std::collections::HashMap;
use std::convert::Infallible;
use std::path::Path;

use anyhow::{bail, Context, Result};
use askama::Template;
use askama_web::WebTemplate;
use axum::{
    extract::{Form, Path as AxumPath, State},
    http::{header, StatusCode},
    response::{sse::{Event, KeepAlive, Sse}, IntoResponse, Response},
};
use futures_util::stream;
use lilstudio_core::{render_text, LilttsMeta, RenderOpts};
use lilstudio_export::{export_book, ExportChapter, ExportFormat, ExportInput, ExportMetadata, NoopObserver};
use lilstudio_pipeline::StyleMix;
use serde::{Deserialize, Serialize};
use lilstudio_core::projects::{Chapter, Project, ProjectStore, Role, MAX_ROLES};
use tokio::sync::broadcast;
use tracing::error;

use crate::{validate_stress_user_text, write_stress_user_file, AppState};

/// Атрибуція для описів аудіокниг (CC BY 4.0 для базових голосів Siren/Boyd).
pub const ATTRIBUTION: &str = "Озвучено LilStudio (Rust-only, без клонування голосу). Базова модель: skypro1111/liltts (MIT); голоси Siren/Boyd із skypro1111/ukrainian_emotional_dataset (CC BY 4.0); похідна модель Morkon/liltts-19-voices-emotional-tts (MIT). Не афілійовано з `skypro1111/liltts`.";

/// Максимум реплік в одній главі в редакторі.
const MAX_LINES: usize = 300;
/// Пауза між репліками при збірці глави (мс).
const LINE_PAUSE_MS: u32 = 80;

/// Офлайн Back-ASR рушій для QC ( feature `sherpa` ).
#[cfg(feature = "sherpa")]
pub type AsrEngine = lilstudio_asr::sherpa::SherpaAsr;

/// Результат ASR-перевірки тейка репліки.
#[derive(Debug, Clone, Serialize)]
pub struct QcView {
    pub reference: String,
    pub text: String,
    pub cer: f64,
    pub wer: f64,
    pub audio_seconds: f64,
    pub rtf: f64,
    pub cer_label: String,
    pub wer_label: String,
    pub audio_label: String,
    pub rtf_label: String,
}

#[cfg(feature = "sherpa")]
impl QcView {
    fn new(reference: String, text: String, cer: f64, wer: f64, audio_seconds: f64, rtf: f64) -> Self {
        Self {
            reference,
            text,
            cer,
            wer,
            audio_seconds,
            rtf,
            cer_label: format!("{cer:.3}"),
            wer_label: format!("{wer:.3}"),
            audio_label: format!("{audio_seconds:.2}"),
            rtf_label: format!("{rtf:.3}"),
        }
    }
}

/// Одна репліка в редакторі.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StudioLine {
    pub id: u64,
    pub text: String,
    pub role: Option<String>,
    pub voice: Option<String>,
    /// Мікс стилів (`StyleMix::parse`: `"радість:0.8,шепіт:0.3"`), порожньо = нейтральна.
    pub style: String,
    pub speed: f32,
    pub takes: Vec<String>,
    pub active_take: Option<String>,
}

impl StudioLine {
    fn new(id: u64, text: String, role: Option<String>) -> Self {
        Self {
            id,
            text,
            role,
            voice: None,
            style: String::new(),
            speed: 0.9,
            takes: Vec::new(),
            active_take: None,
        }
    }
}

/// Повідомлення прогресу для SSE.
#[derive(Debug, Clone, Serialize)]
pub struct Progress {
    pub step: String,
    pub done: usize,
    pub total: usize,
}

/// Стан редактора в пам'яті сервера.
pub struct Studio {
    pub project: Project,
    pub chapter: usize,
    pub lines: Vec<StudioLine>,
    /// Збережені репліки інших глав (щоб правки й тейки не губились при перемиканні).
    pub chapter_lines: HashMap<usize, Vec<StudioLine>>,
    pub next_line_id: u64,
    pub selected: Option<u64>,
    /// Ідентифікатори останніх зібраних глав у кеші аудіо.
    pub chapter_takes: Vec<String>,
    /// Завантаження експортованих файлів: (id, ім'я файлу, MIME).
    pub exports: Vec<(String, String, String)>,
    pub qc_result: Option<QcView>,
    /// Чи вмикати ASR-QC у UI (за замовчуванням вимкнено; користувач вмикає галочкою).
    pub qc_enabled: bool,
    pub status: String,
    pub events: broadcast::Sender<String>,
}

impl Studio {
    pub fn new(default_voice: &str) -> Self {
        let mut project = Project::new("Новий проєкт");
        project.settings.voice = Some(default_voice.into());
        let (events, _) = broadcast::channel(64);
        Self {
            project,
            chapter: 0,
            lines: Vec::new(),
            chapter_lines: HashMap::new(),
            next_line_id: 1,
            selected: None,
            chapter_takes: Vec::new(),
            exports: Vec::new(),
            qc_result: None,
            qc_enabled: false,
            status: "Імпортуйте текст або .speechproj, щоб почати".into(),
            events,
        }
    }

    pub fn emit(&self, step: impl Into<String>, done: usize, total: usize) {
        if let Ok(json) = serde_json::to_string(&Progress {
            step: step.into(),
            done,
            total,
        }) {
            let _ = self.events.send(json);
        }
    }

    pub fn chapter_mut(&mut self) -> Option<&mut Chapter> {
        self.project.chapters.get_mut(self.chapter)
    }

    /// Синхронізувати тексти реплік у `.speechproj` і позначити главу застарілою.
    pub fn sync_chapter(&mut self) {
        let text = self.lines.iter().map(|l| l.text.as_str()).collect::<Vec<_>>().join("\n");
        if let Some(ch) = self.chapter_mut() {
            ch.text = text;
            ch.mark_stale();
        }
        self.chapter_lines.insert(self.chapter, self.lines.clone());
        self.project.touch();
    }

    /// Вибрати главу й завантажити її репліки (збережені або з тексту).
    pub fn select_chapter(&mut self, index: usize) -> Result<()> {
        if index >= self.project.chapters.len() {
            bail!("немає глави з індексом {index}");
        }
        if index == self.chapter {
            return Ok(());
        }
        self.chapter_lines.insert(self.chapter, std::mem::take(&mut self.lines));
        self.chapter = index;
        let roles: Vec<String> = self.project.roles.iter().map(|r| r.name.clone()).collect();
        self.lines = match self.chapter_lines.get(&index) {
            Some(cached) => cached.clone(),
            None => {
                let mut lines = split_lines(&self.project.chapters[index].text, &roles);
                for line in &mut lines {
                    line.id = self.next_line_id;
                    self.next_line_id += 1;
                }
                lines
            }
        };
        self.selected = self.lines.first().map(|l| l.id);
        self.status = format!("Глава {} · реплік: {}", index + 1, self.lines.len());
        Ok(())
    }

    /// Зберегти проєкт і репліки на диск, якщо налаштовано `--projects-dir`.
    pub fn persist(&self, projects_dir: Option<&Path>) -> Result<()> {
        let Some(dir) = projects_dir else { return Ok(()); };
        let store = ProjectStore::new(dir)?;
        if store.exists(&self.project.id) {
            let mut p = self.project.clone();
            store.save(&mut p)?;
        } else {
            store.create(&self.project)?;
        }
        let sidecar = dir.join(&self.project.id).join("studio-lines.json");
        let mut all = self.chapter_lines.clone();
        all.insert(self.chapter, self.lines.clone());
        let json = serde_json::to_vec_pretty(&all)?;
        std::fs::write(sidecar, json)?;
        Ok(())
    }
}

/// Розбити текст на репліки за реченнями, розпізнавши префікси ролей `Ім'я: ...` / `[Ім'я] ...`.
pub fn split_lines(text: &str, known_roles: &[String]) -> Vec<StudioLine> {
    let mut out = Vec::new();
    let mut next_id = 1u64;
    for paragraph in text.split('\n') {
        let paragraph = paragraph.trim();
        if paragraph.is_empty() {
            continue;
        }
        for sentence in split_sentences(paragraph) {
            if out.len() >= MAX_LINES {
                return out;
            }
            let (role, body) = parse_role_prefix(&sentence, known_roles);
            let body = body.trim();
            if !body.is_empty() {
                out.push(StudioLine::new(next_id, body.to_string(), role));
                next_id += 1;
            }
        }
    }
    out
}

fn split_sentences(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        cur.push(c);
        if matches!(c, '.' | '!' | '?' | '…') {
            while let Some(&next) = chars.peek() {
                if matches!(next, '"' | '\'' | '»' | ')' | '!' | '?' | '.') {
                    cur.push(chars.next().unwrap());
                } else {
                    break;
                }
            }
            if !cur.trim().is_empty() {
                out.push(cur.trim().to_string());
            }
            cur.clear();
            while let Some(&next) = chars.peek() {
                if next.is_whitespace() {
                    chars.next();
                } else {
                    break;
                }
            }
        }
    }
    if !cur.trim().is_empty() {
        out.push(cur.trim().to_string());
    }
    out
}

/// Повернути `(роль, текст без префікса)` якщо рядок починається з `Ім'я:` або `[Ім'я]`.
fn parse_role_prefix(sentence: &str, known_roles: &[String]) -> (Option<String>, String) {
    if let Some(pos) = sentence.find(':') {
        let name = sentence[..pos].trim();
        if is_plausible_role(name, known_roles) {
            return (Some(name.to_string()), sentence[pos + 1..].trim().to_string());
        }
    }
    if let Some(end) = sentence.find(']') {
        let name = sentence[1..end].trim();
        if sentence.starts_with('[') && is_plausible_role(name, known_roles) {
            return (Some(name.to_string()), sentence[end + 1..].trim().to_string());
        }
    }
    (None, sentence.to_string())
}

fn is_plausible_role(name: &str, known_roles: &[String]) -> bool {
    !name.is_empty()
        && name.chars().count() <= 60
        && !name.chars().any(|c| c.is_control() || matches!(c, '[' | ']' | ':'))
        && (known_roles.iter().any(|r| r.eq_ignore_ascii_case(name))
            || name.chars().next().is_some_and(char::is_uppercase))
}

fn ensure_role(project: &mut Project, name: &str) {
    if project.roles.iter().any(|r| r.name.eq_ignore_ascii_case(name)) {
        return;
    }
    if project.roles.len() < MAX_ROLES {
        project.roles.push(Role::new(name));
    }
}

/// Побудувати `RenderOpts` для репліки: роль -> голос репліки -> голос проєкту.
pub fn line_opts(line: &StudioLine, project: &Project, default_voice: &str, meta: &LilttsMeta) -> Result<RenderOpts> {
    let voice = line
        .voice
        .clone()
        .or_else(|| {
            line.role.as_ref().and_then(|name| {
                project.roles.iter().find(|r| r.name == *name).and_then(|r| r.voice.clone())
            })
        })
        .unwrap_or_else(|| {
            project.settings.voice.clone().unwrap_or_else(|| default_voice.into())
        });
    let mut opts = RenderOpts::from_project(project);
    opts.voice = Some(voice);
    opts.speed = line.speed;
    if !line.style.trim().is_empty() {
        opts = opts.with_style_spec(line.style.trim(), meta)?;
    }
    Ok(opts)
}

// ---------- Подання для шаблонів ----------

#[derive(Debug, Clone)]
pub struct ChapterView {
    pub index: usize,
    pub title: String,
    pub chars: usize,
    pub status: &'static str,
    pub active: bool,
}

#[derive(Debug, Clone)]
pub struct RoleView {
    pub name: String,
    pub voice: String,
    pub voice_options: Vec<(String, String, bool)>,
}

#[derive(Debug, Clone)]
pub struct LineView {
    pub id: u64,
    pub text: String,
    pub role: String,
    pub role_options: Vec<(String, String, bool)>,
    pub voice: String,
    pub style: String,
    pub speed: f32,
    pub active_take: Option<String>,
    pub take_count: usize,
    pub selected: bool,
}

#[derive(Template, WebTemplate)]
#[template(path = "studio.html")]
pub struct StudioTemplate {
    pub body_html: String,
}

impl StudioTemplate {
    pub fn new(body: StudioBodyTemplate) -> Self {
        Self {
            body_html: body
                .render()
                .unwrap_or_else(|e| format!("<p>Помилка шаблону: {e}</p>")),
        }
    }
}

#[derive(Debug, Clone)]
pub struct ExportView {
    pub id: String,
    pub filename: String,
    pub mime: String,
}

#[derive(Template, WebTemplate)]
#[template(path = "partials/studio_body.html")]
pub struct StudioBodyTemplate {
    pub title: String,
    pub project_id: String,
    pub chapters: Vec<ChapterView>,
    pub chapter_idx: usize,
    pub chapter_title: String,
    pub roles: Vec<RoleView>,
    pub lines: Vec<LineView>,
    pub voices: Vec<String>,
    pub styles: Vec<(String, String)>,
    pub selected_line: Option<LineView>,
    pub chapter_audio: Option<String>,
    pub last_export: Option<ExportView>,
    pub status: String,
    pub error: String,
    pub attribution: String,
    pub su_entries: usize,
    pub su_text: String,
    pub su_status: String,
    pub qc_status: String,
    pub qc_result: Option<QcView>,
    pub asr_available: bool,
    pub qc_enabled: bool,
    pub formats: Vec<(String, String)>,
}

fn body_view(state: &AppState, error: String) -> StudioBodyTemplate {
    let s = state.studio.lock().unwrap_or_else(|e| e.into_inner());
    let (voices, styles, su_entries, su_text) = {
        let p = state.pipeline.lock().unwrap_or_else(|e| e.into_inner());
        let styles = crate::ui::styles_for_ui(p.tts().meta.styles.len())
            .into_iter()
            .map(|(style, _)| (style.clone(), crate::ui::style_label(&style)))
            .collect();
        (p.tts().meta.voices.clone(), styles, p.stress_user_len(), p.stress_user_text())
    };
    let role_names: Vec<String> = s.project.roles.iter().map(|r| r.name.clone()).collect();
    let chapters = s
        .project
        .chapters
        .iter()
        .enumerate()
        .map(|(index, c)| ChapterView {
            index,
            title: c.title.clone(),
            chars: c.char_count(),
            status: c.status.as_str(),
            active: index == s.chapter,
        })
        .collect();
    let roles = s
        .project
        .roles
        .iter()
        .map(|r| RoleView {
            name: r.name.clone(),
            voice: r.voice.clone().unwrap_or_default(),
            voice_options: std::iter::once((String::new(), "(голос проєкту)".to_string()))
                .chain(voices.iter().map(|v| (v.clone(), v.clone())))
                .map(|(value, label)| {
                    let selected = r.voice.as_deref()
                        == (if value.is_empty() { None } else { Some(value.as_str()) });
                    (value, label, selected)
                })
                .collect(),
        })
        .collect();
    let line_view = |l: &StudioLine| LineView {
        id: l.id,
        text: l.text.clone(),
        role: l.role.clone().unwrap_or_default(),
        role_options: std::iter::once(String::new())
            .chain(role_names.iter().cloned())
            .map(|value| {
                let label = if value.is_empty() { "нарація".to_string() } else { value.clone() };
                let selected = l.role.as_deref()
                    == (if value.is_empty() { None } else { Some(value.as_str()) });
                (value, label, selected)
            })
            .collect(),
        voice: l.voice.clone().unwrap_or_default(),
        style: l.style.clone(),
        speed: l.speed,
        active_take: l.active_take.clone(),
        take_count: l.takes.len(),
        selected: s.selected == Some(l.id),
    };
    let lines: Vec<LineView> = s.lines.iter().map(line_view).collect();
    let selected_line = s.selected.and_then(|id| s.lines.iter().find(|l| l.id == id)).map(line_view);
    let chapter_title = s
        .project
        .chapters
        .get(s.chapter)
        .map(|c| c.title.clone())
        .unwrap_or_default();
    let chapter_audio = s.chapter_takes.last().cloned();
    let last_export = s.exports.last().map(|(id, filename, mime)| ExportView {
        id: id.clone(),
        filename: filename.clone(),
        mime: mime.clone(),
    });

    StudioBodyTemplate {
        title: s.project.title.clone(),
        project_id: s.project.id.clone(),
        chapters,
        chapter_idx: s.chapter,
        chapter_title,
        roles,
        lines,
        voices,
        styles,
        selected_line,
        chapter_audio,
        last_export,
        status: s.status.clone(),
        error,
        attribution: ATTRIBUTION.to_string(),
        su_entries,
        su_text,
        su_status: String::new(),
        qc_status: match &state.model.asr_model {
            Some(name) if s.qc_enabled => format!("ASR QC: увімкнено ({name})"),
            Some(name) => format!("ASR QC: доступний, вимкнено ({name})"),
            None => "ASR QC: недоступний (сервер без sherpa)".into(),
        },
        qc_result: s.qc_result.clone(),
        asr_available: state.model.asr_model.is_some(),
        qc_enabled: s.qc_enabled,
        formats: ["wav", "mp3", "ogg", "flac", "m4b"]
            .iter()
            .map(|f| (f.to_string(), f.to_uppercase()))
            .collect(),
    }
}

fn body_error(state: &AppState, status: StatusCode, message: &str) -> Response {
    (status, body_view(state, message.to_string())).into_response()
}

// ---------- Обробники ----------

pub async fn studio_get(State(state): State<AppState>) -> StudioTemplate {
    StudioTemplate::new(body_view(&state, String::new()))
}

/// Потік прогресу SSE (`text/event-stream`).
pub async fn studio_events(State(state): State<AppState>) -> Sse<impl futures_util::Stream<Item = std::result::Result<Event, Infallible>>> {
    let rx = {
        let s = state.studio.lock().unwrap_or_else(|e| e.into_inner());
        s.events.subscribe()
    };
    let stream = stream::unfold(rx, |mut rx| async move {
        loop {
            match rx.recv().await {
                Ok(data) => return Some((Ok(Event::default().data(data)), rx)),
                Err(broadcast::error::RecvError::Lagged(_)) => continue,
                Err(broadcast::error::RecvError::Closed) => return None,
            }
        }
    });
    Sse::new(stream).keep_alive(KeepAlive::default())
}

#[derive(Debug, Deserialize)]
pub struct ImportForm {
    pub title: Option<String>,
    pub text: String,
}

pub async fn studio_import(State(state): State<AppState>, Form(form): Form<ImportForm>) -> Response {
    let text = form.text.trim().to_string();
    let title = form.title.as_deref().map(str::trim).filter(|t| !t.is_empty()).map(str::to_string);
    if text.is_empty() {
        return body_error(&state, StatusCode::BAD_REQUEST, "порожній текст імпорту");
    }
    let limit = if state.max_chars > 0 { state.max_chars } else { 20_000 }.max(20_000);
    if text.chars().count() > limit {
        return body_error(&state, StatusCode::BAD_REQUEST, "текст імпорту перевищує ліміт");
    }

    let result = tokio::task::spawn_blocking({
        let projects_dir = state.projects_dir.clone();
        let default_voice = state.default_voice.clone();
        move || -> Result<Studio> {
            let mut project = if text.starts_with('{') {
                let mut p = ProjectStore::parse_speechproj(text.as_bytes())
                    .context("не вдалося розпарсити .speechproj")?;
                p.reset_for_import();
                if let Some(title) = title {
                    p.title = title;
                }
                p
            } else {
                let mut p = Project::new(title.as_deref().unwrap_or("Імпортована книга"));
                p.settings.voice = Some(default_voice.clone());
                p.chapters = split_chapters(&text)
                    .into_iter()
                    .enumerate()
                    .map(|(i, (ch_title, body))| Chapter::new(i, ch_title, body))
                    .collect();
                p
            };
            if project.chapters.is_empty() {
                bail!("у проєкті немає глав");
            }
            project.validate()?;
            let mut studio = Studio::new(&default_voice);
            studio.project = project.clone();
            let (events, _) = broadcast::channel(64);
            studio.events = events;

            // Зареєструвати ролі з префіксів `Ім'я: ...` і розбити на репліки.
            let mut next_id = 1u64;
            for (ci, ch) in project.chapters.clone().iter().enumerate() {
                let roles: Vec<String> = project.roles.iter().map(|r| r.name.clone()).collect();
                let mut lines = split_lines(&ch.text, &roles);
                for line in &mut lines {
                    line.id = next_id;
                    next_id += 1;
                    if let Some(role) = &line.role {
                        ensure_role(&mut project, role);
                    }
                }
                studio.chapter_lines.insert(ci, lines);
            }
            studio.next_line_id = next_id;
            studio.lines = studio.chapter_lines.get(&0).cloned().unwrap_or_default();
            studio.selected = studio.lines.first().map(|l| l.id);
            studio.project = project;
            studio.chapter = 0;
            studio.status = format!(
                "Імпортовано «{}» · глав: {} · реплік у главі 1: {}",
                studio.project.title,
                studio.project.chapters.len(),
                studio.lines.len()
            );
            studio.emit("Імпорт завершено", 1, 1);
            studio.persist(projects_dir.as_deref())?;
            Ok(studio)
        }
    })
    .await;

    match result {
        Ok(Ok(new_studio)) => {
            {
                let mut s = state.studio.lock().unwrap_or_else(|e| e.into_inner());
                *s = new_studio;
            }
            (body_view(&state, String::new())).into_response()
        }
        Ok(Err(e)) => body_error(&state, StatusCode::BAD_REQUEST, &e.to_string()),
        Err(e) => body_error(&state, StatusCode::INTERNAL_SERVER_ERROR, &format!("задача імпорту впала: {e}")),
    }
}

/// Розбити текст на глави за заголовками `#`/`##` або подвійним порожнім рядком.
pub fn split_chapters(text: &str) -> Vec<(String, String)> {
    let mut chapters = Vec::new();
    let mut title = String::new();
    let mut body = String::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if let Some(heading) = trimmed.strip_prefix("## ").or_else(|| trimmed.strip_prefix("# ")) {
            if !body.trim().is_empty() || !title.is_empty() {
                chapters.push((if title.is_empty() { "Розділ".into() } else { title.clone() }, body.trim().to_string()));
            }
            title = heading.trim().to_string();
            body.clear();
        } else {
            body.push_str(line);
            body.push('\n');
        }
    }
    if !body.trim().is_empty() || !title.is_empty() {
        chapters.push((if title.is_empty() { "Розділ 1".into() } else { title }, body.trim().to_string()));
    }
    chapters.retain(|(_, body)| !body.is_empty());
    if chapters.is_empty() {
        chapters.push(("Розділ 1".into(), text.trim().to_string()));
    }
    chapters
}

#[derive(Debug, Deserialize)]
pub struct ChapterForm {
    pub index: usize,
    pub title: Option<String>,
}

pub async fn studio_chapter(State(state): State<AppState>, Form(form): Form<ChapterForm>) -> Response {
    let res = {
        let mut s = state.studio.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(title) = form.title.as_deref().map(str::trim).filter(|t| !t.is_empty()) {
            if let Some(ch) = s.project.chapters.get_mut(form.index) {
                ch.title = title.into();
            }
        }
        s.select_chapter(form.index)
    };
    match res {
        Ok(()) => body_view(&state, String::new()).into_response(),
        Err(e) => body_error(&state, StatusCode::BAD_REQUEST, &e.to_string()),
    }
}

#[derive(Debug, Deserialize)]
pub struct RoleForm {
    pub name: String,
    pub voice: Option<String>,
}

pub async fn studio_role(State(state): State<AppState>, Form(form): Form<RoleForm>) -> Response {
    let voice = form.voice.as_deref().map(str::trim).filter(|v| !v.is_empty()).map(str::to_string);
    if let Some(v) = &voice {
        let known = state.pipeline.lock().unwrap_or_else(|e| e.into_inner()).tts().meta.voices.clone();
        if !known.contains(v) {
            return body_error(&state, StatusCode::BAD_REQUEST, "невідомий голос ролі");
        }
    }
    let res = {
        let mut s = state.studio.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(role) = s.project.roles.iter_mut().find(|r| r.name == form.name) {
            role.voice = voice;
            s.project.mark_all_stale();
            s.status = format!("Роль «{}» оновлено", form.name);
            s.emit("Роль оновлено", 1, 1);
            s.persist(state.projects_dir.as_deref()).map_err(|e| e.to_string())
        } else {
            Err(format!("немає ролі «{}»", form.name))
        }
    };
    match res {
        Ok(()) => body_view(&state, String::new()).into_response(),
        Err(e) => body_error(&state, StatusCode::BAD_REQUEST, &e),
    }
}

#[derive(Debug, Deserialize)]
pub struct SelectForm {
    pub id: u64,
}

#[derive(Debug, Deserialize)]
pub struct QcToggleForm {
    #[serde(default)]
    pub enabled: Option<String>,
}

pub async fn studio_qc_toggle(State(state): State<AppState>, Form(form): Form<QcToggleForm>) -> Response {
    let mut s = state.studio.lock().unwrap_or_else(|e| e.into_inner());
    s.qc_enabled = form.enabled.as_deref() == Some("1") || form.enabled.as_deref() == Some("on") || form.enabled.as_deref() == Some("true");
    if s.qc_enabled && state.model.asr_model.is_none() {
        s.qc_enabled = false;
        drop(s);
        return body_error(&state, StatusCode::SERVICE_UNAVAILABLE, "ASR QC недоступний: сервер запущено без --features sherpa / --asr-model-dir");
    }
    let status = if s.qc_enabled { "ASR QC увімкнено (опційно)".into() } else { "ASR QC вимкнено".into() };
    s.status = status;
    drop(s);
    body_view(&state, String::new()).into_response()
}

pub async fn studio_line_select(State(state): State<AppState>, Form(form): Form<SelectForm>) -> Response {
    {
        let mut s = state.studio.lock().unwrap_or_else(|e| e.into_inner());
        s.selected = s.lines.iter().find(|l| l.id == form.id).map(|l| l.id);
    }
    body_view(&state, String::new()).into_response()
}

#[derive(Debug, Deserialize)]
pub struct LineSaveForm {
    pub id: u64,
    pub text: String,
    pub role: Option<String>,
    pub voice: Option<String>,
    #[serde(default)]
    pub style: String,
    #[serde(default = "default_speed")]
    pub speed: f32,
    pub add_stress_word: Option<String>,
    pub stress_pos: Option<usize>,
}

fn default_speed() -> f32 { 0.9 }

pub async fn studio_line_save(State(state): State<AppState>, Form(form): Form<LineSaveForm>) -> Response {
    // «У словник»: додати слово з ручним наголосом у stress_user.txt.
    if let Some(word) = form.add_stress_word.as_deref().map(str::trim).filter(|w| !w.is_empty()) {
        let pos = form.stress_pos.unwrap_or(0);
        return add_stress_word(&state, word, pos);
    }

    let text = form.text.trim().to_string();
    if text.is_empty() {
        return body_error(&state, StatusCode::BAD_REQUEST, "репліка не може бути порожньою");
    }
    if !(0.25..=4.0).contains(&form.speed) || !form.speed.is_finite() {
        return body_error(&state, StatusCode::BAD_REQUEST, "швидкість має бути в межах [0.25, 4.0]");
    }
    let style = form.style.trim().to_string();
    {
        let meta = state.pipeline.lock().unwrap_or_else(|e| e.into_inner()).tts().meta.clone();
        if !style.is_empty() && StyleMix::parse(&style, &meta).is_err() {
            return body_error(&state, StatusCode::BAD_REQUEST, "невідомий стиль або вага у міксі");
        }
    }
    let voice = form.voice.as_deref().map(str::trim).filter(|v| !v.is_empty()).map(str::to_string);
    if let Some(v) = &voice {
        let known = state.pipeline.lock().unwrap_or_else(|e| e.into_inner()).tts().meta.voices.clone();
        if !known.contains(v) {
            return body_error(&state, StatusCode::BAD_REQUEST, "невідомий голос");
        }
    }
    let role = form.role.as_deref().map(str::trim).filter(|r| !r.is_empty()).map(str::to_string);

    let res = {
        let mut s = state.studio.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(line) = s.lines.iter_mut().find(|l| l.id == form.id) {
            line.text = text;
            line.role = role;
            line.voice = voice;
            line.style = style;
            line.speed = form.speed;
            let assigned_role = line.role.clone();
            if let Some(r) = assigned_role {
                ensure_role(&mut s.project, &r);
            }
            s.selected = Some(form.id);
            s.sync_chapter();
            s.status = "Репліку оновлено (глава позначена як застаріла)".into();
            s.emit("Репліку збережено", 1, 1);
            s.persist(state.projects_dir.as_deref()).map_err(|e| e.to_string())
        } else {
            Err(format!("немає репліки з id {}", form.id))
        }
    };
    match res {
        Ok(()) => body_view(&state, String::new()).into_response(),
        Err(e) => body_error(&state, StatusCode::BAD_REQUEST, &e),
    }
}

fn add_stress_word(state: &AppState, word: &str, pos: usize) -> Response {
    let Some(path) = state.model.stress_user.clone() else {
        return body_error(state, StatusCode::BAD_REQUEST, "шлях stress_user.txt не налаштований");
    };
    let chars: Vec<char> = word.chars().collect();
    if pos >= chars.len() {
        return body_error(state, StatusCode::BAD_REQUEST, "номер наголошеного символу поза словом");
    }
    let mut marked = String::new();
    for (i, c) in chars.iter().enumerate() {
        if i == pos {
            marked.push(*c);
            marked.push('+');
        } else {
            marked.push(*c);
        }
    }
    let text = {
        let p = state.pipeline.lock().unwrap_or_else(|e| e.into_inner());
        let mut entries: Vec<String> = p.stress_user_text().lines().map(str::to_string).collect();
        let key: String = marked.chars().filter(|c| *c != '+').collect();
        entries.retain(|e| {
            let existing: String = e.chars().filter(|c| *c != '+' && *c != '\u{0301}' && *c != '\u{02C8}').collect();
            !existing.eq_ignore_ascii_case(&key)
        });
        if let Err(msg) = validate_stress_user_text(&entries.join("\n")) {
            return body_error(state, StatusCode::BAD_REQUEST, msg);
        }
        entries.push(marked.clone());
        entries.join("\n")
    };
    let user = lilstudio_pipeline::StressUser::from_str(&text);
    let file_text = user.to_file_text();
    let entries = user.len();
    if let Err(e) = write_stress_user_file(Path::new(&path), &file_text) {
        return body_error(state, StatusCode::INTERNAL_SERVER_ERROR, &format!("не вдалося зберегти словник: {e}"));
    }
    {
        let mut p = state.pipeline.lock().unwrap_or_else(|e| e.into_inner());
        p.set_stress_user(user);
    }
    let mut view = body_view(state, String::new());
    view.su_text = file_text;
    view.su_entries = entries;
    view.su_status = format!("Додано «{marked}»");
    view.status = format!("Словник наголосів: додано «{marked}»");
    view.into_response()
}

/// Рендер однієї репліки (новий тейк для A/B).
pub async fn studio_line_render(State(state): State<AppState>, Form(form): Form<SelectForm>) -> Response {
    let job = {
        let s = state.studio.lock().unwrap_or_else(|e| e.into_inner());
        let Some(line) = s.lines.iter().find(|l| l.id == form.id).cloned() else {
            return body_error(&state, StatusCode::BAD_REQUEST, "немає репліки з таким id");
        };
        let project = s.project.clone();
        let meta = state.pipeline.lock().unwrap_or_else(|e| e.into_inner()).tts().meta.clone();
        (line, project, meta)
    };
    let opts = match line_opts(&job.0, &job.1, &state.default_voice, &job.2) {
        Ok(o) => o,
        Err(e) => return body_error(&state, StatusCode::BAD_REQUEST, &e.to_string()),
    };
    let pipeline = state.pipeline.clone();
    let cache = state.audio_cache.clone();
    let events = {
        let s = state.studio.lock().unwrap_or_else(|e| e.into_inner());
        s.emit("Рендер репліки…", 0, 1);
        s.events.clone()
    };
    let res = tokio::task::spawn_blocking(move || -> Result<String> {
        let p = pipeline.lock().unwrap_or_else(|e| e.into_inner());
        let wav = render_text(&p, &job.1, &job.0.text, &opts)?;
        let mut c = cache.lock().unwrap_or_else(|e| e.into_inner());
        let id = c.insert(wav);
        let _ = events.send(serde_json::json!({"step":"Тейк репліки готовий","done":1,"total":1}).to_string());
        Ok(id)
    })
    .await;

    match res {
        Ok(Ok(id)) => {
            {
                let mut s = state.studio.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(line) = s.lines.iter_mut().find(|l| l.id == form.id) {
                    line.takes.push(id.clone());
                    line.active_take = Some(id);
                }
                s.selected = Some(form.id);
                s.status = "Тейк репліки згенеровано".into();
            }
            body_view(&state, String::new()).into_response()
        }
        Ok(Err(e)) => {
            error!(error = %e, "line render failed");
            body_error(&state, StatusCode::INTERNAL_SERVER_ERROR, &e.to_string())
        }
        Err(e) => body_error(&state, StatusCode::INTERNAL_SERVER_ERROR, &format!("задача рендеру впала: {e}")),
    }
}

/// Рендер усієї глави репліка за реплікою з SSE-прогресом.
fn render_chapter_lines(
    state: &AppState,
) -> Result<(String, Vec<(u64, String)>)> {
    let (lines, project, meta, default_voice, events) = {
        let s = state.studio.lock().unwrap_or_else(|e| e.into_inner());
        (
            s.lines.clone(),
            s.project.clone(),
            state.pipeline.lock().unwrap_or_else(|e| e.into_inner()).tts().meta.clone(),
            state.default_voice.clone(),
            s.events.clone(),
        )
    };
    if lines.is_empty() {
        bail!("у главі немає реплік");
    }
    let pipeline = state.pipeline.clone();
    let cache = state.audio_cache.clone();
    let p = pipeline.lock().unwrap_or_else(|e| e.into_inner());
    let sample_rate = p.tts().meta.sample_rate;
    let total = lines.len();
    let mut chunks: Vec<Vec<f32>> = Vec::with_capacity(total);
    let mut per_line = Vec::with_capacity(total);
    let mut c = cache.lock().unwrap_or_else(|e| e.into_inner());
    let mut last_err = None;

    for (i, line) in lines.iter().enumerate() {
        let _ = events.send(serde_json::json!({
            "step": format!("Рендер репліки {}/{}", i + 1, total),
            "done": i,
            "total": total
        }).to_string());
        match line_opts(line, &project, &default_voice, &meta)
            .and_then(|opts| render_text(&p, &project, &line.text, &opts))
        {
            Ok(wav) => {
                let mut reader = hound::WavReader::new(std::io::Cursor::new(&wav))?;
                let samples = reader.samples::<i16>()
                    .map(|s| s.map(|v| v as f32 / 32768.0))
                    .collect::<std::result::Result<Vec<_>, _>>()?;
                let id = c.insert(wav);
                per_line.push((line.id, id.clone()));
                chunks.push(samples);
            }
            Err(e) => {
                last_err = Some(e);
                break;
            }
        }
    }
    if let Some(e) = last_err {
        return Err(e);
    }
    let mut audio = lilstudio_audio::join_with_silence(&chunks, LINE_PAUSE_MS, sample_rate);
    lilstudio_audio::normalize_peak(&mut audio, 0.99);
    let wav = lilstudio_audio::wav_bytes(&audio, sample_rate);
    let id = c.insert(wav);
    let _ = events.send(serde_json::json!({
        "step": "Глава готова",
        "done": total,
        "total": total
    }).to_string());
    Ok((id, per_line))
}

pub async fn studio_chapter_render(State(state): State<AppState>) -> Response {
    let res = tokio::task::spawn_blocking({
        let state = state.clone();
        move || render_chapter_lines(&state)
    })
    .await;
    match res {
        Ok(Ok((id, per_line))) => {
            {
                let mut s = state.studio.lock().unwrap_or_else(|e| e.into_inner());
                s.chapter_takes.push(id.clone());
                if s.chapter_takes.len() > 8 {
                    s.chapter_takes.remove(0);
                }
                for (line_id, take_id) in per_line {
                    if let Some(line) = s.lines.iter_mut().find(|l| l.id == line_id) {
                        line.takes.push(take_id.clone());
                        line.active_take = Some(take_id);
                    }
                }
                s.status = "Глава зібрана з реплік (пауза 80 мс, пік 0.99)".into();
            }
            body_view(&state, String::new()).into_response()
        }
        Ok(Err(e)) => body_error(&state, StatusCode::INTERNAL_SERVER_ERROR, &e.to_string()),
        Err(e) => body_error(&state, StatusCode::INTERNAL_SERVER_ERROR, &format!("задача рендеру впала: {e}")),
    }
}

#[derive(Debug, Deserialize)]
pub struct ExportForm {
    #[serde(default = "default_wav")]
    pub format: String,
}

fn default_wav() -> String { "wav".into() }

pub async fn studio_export(State(state): State<AppState>, Form(form): Form<ExportForm>) -> Response {
    let fmt = form.format.trim().to_ascii_lowercase();
    let encoded = if fmt == "wav" {
        None
    } else {
        match ExportFormat::parse(&fmt) {
            Some(f) => Some(f),
            None => return body_error(&state, StatusCode::BAD_REQUEST, "підтримувані формати: wav, mp3, ogg, flac, m4b"),
        }
    };
    let res = tokio::task::spawn_blocking({
        let state = state.clone();
        move || -> Result<(Vec<u8>, String)> {
            let (wav, chapter_title, book_title, author, chapter_index) = {
                let cache = state.audio_cache.lock().unwrap_or_else(|e| e.into_inner());
                let s = state.studio.lock().unwrap_or_else(|e| e.into_inner());
                let id = s.chapter_takes.last().context("спершу зберіть главу")?;
                let wav = cache.get(id).context("WAV глави не знайдено у кеші")?.to_vec();
                (
                    wav,
                    s.project.chapters.get(s.chapter).map(|c| c.title.clone()).unwrap_or_default(),
                    s.project.title.clone(),
                    s.project.author.clone(),
                    s.chapter,
                )
            };
            let Some(fmt) = encoded else {
                return Ok((wav, book_title));
            };
            let tmp = std::env::temp_dir().join(format!("lilstudio-export-{}.wav", uuid::Uuid::new_v4()));
            std::fs::write(&tmp, &wav)?;
            let mut out = Vec::new();
            let export_res = export_book(
                &ExportInput {
                    format: fmt,
                    bitrate_kbps: 0,
                    metadata: ExportMetadata {
                        title: book_title.clone(),
                        author,
                        description: Some(ATTRIBUTION.into()),
                        language: "uk".into(),
                        ..Default::default()
                    },
                    cover: None,
                    chapters: vec![ExportChapter {
                        index: chapter_index,
                        title: format!("{}. {}", chapter_index + 1, chapter_title),
                        wav_path: tmp.clone(),
                        cues: Vec::new(),
                    }],
                },
                &mut out,
                &mut NoopObserver,
            );
            let _ = std::fs::remove_file(&tmp);
            export_res?;
            Ok((out, book_title))
        }
    })
    .await;

    match res {
        Ok(Ok((bytes, book_title))) => {
            let ext = encoded.map(|f| f.extension()).unwrap_or("wav");
            let mime = encoded.map(|f| f.mime().to_string()).unwrap_or_else(|| "audio/wav".into());
            let id = state.audio_cache.lock().unwrap_or_else(|e| e.into_inner()).insert(bytes);
            let filename = format!("lilstudio-{}.{ext}", safe_filename(&book_title));
            {
                let mut s = state.studio.lock().unwrap_or_else(|e| e.into_inner());
                s.exports.push((id, filename.clone(), mime));
                if s.exports.len() > 8 { s.exports.remove(0); }
                s.status = format!("Експортовано {filename}");
            }
            body_view(&state, String::new()).into_response()
        }
        Ok(Err(e)) => body_error(&state, StatusCode::BAD_REQUEST, &e.to_string()),
        Err(e) => body_error(&state, StatusCode::INTERNAL_SERVER_ERROR, &format!("задача експорту впала: {e}")),
    }
}

fn safe_filename(s: &str) -> String {
    let out: String = s.chars().map(|c| if c.is_alphanumeric() || c == '-' || c == '_' { c } else { '_' }).collect();
    let out = out.trim_matches('_').to_string();
    if out.is_empty() { "book".into() } else { out.chars().take(60).collect() }
}

pub async fn studio_download(State(state): State<AppState>, AxumPath(id): AxumPath<String>) -> Response {
    let entry = {
        let s = state.studio.lock().unwrap_or_else(|e| e.into_inner());
        s.exports.iter().rev().find(|(i, _, _)| *i == id).cloned()
    };
    let Some((_, filename, mime)) = entry else {
        return (StatusCode::NOT_FOUND, "export not found").into_response();
    };
    let bytes = {
        let c = state.audio_cache.lock().unwrap_or_else(|e| e.into_inner());
        c.get(&id).map(|v| v.to_vec())
    };
    match bytes {
        Some(bytes) => (
            StatusCode::OK,
            [
                (header::CONTENT_TYPE, mime),
                (header::CONTENT_DISPOSITION, format!("attachment; filename=\"{filename}\"")),
            ],
            bytes,
        ).into_response(),
        None => (StatusCode::NOT_FOUND, "export not found").into_response(),
    }
}

/// Зберегти поточний проєкт як `.speechproj` на диск (кнопка в UI).
pub async fn studio_save(State(state): State<AppState>) -> Response {
    let res = {
        let mut s = state.studio.lock().unwrap_or_else(|e| e.into_inner());
        s.sync_chapter();
        if let Err(e) = s.project.validate() {
            return body_error(&state, StatusCode::BAD_REQUEST, &e.to_string());
        }
        s.persist(state.projects_dir.as_deref())
    };
    match res {
        Ok(()) => {
            let mut view = body_view(&state, String::new());
            view.status = "Проєкт збережено (.speechproj)".into();
            view.into_response()
        }
        Err(e) => body_error(&state, StatusCode::INTERNAL_SERVER_ERROR, &e.to_string()),
    }
}

/// QC обраного тейка через офлайн Back-ASR (`--features sherpa --asr-model-dir ...`).
pub async fn studio_qc(State(state): State<AppState>, Form(form): Form<SelectForm>) -> Response {
    #[cfg(feature = "sherpa")]
    {
        let enabled = { state.studio.lock().unwrap_or_else(|e| e.into_inner()).qc_enabled };
        if !enabled {
            return body_error(&state, StatusCode::BAD_REQUEST, "ASR QC вимкнено: увімкніть галочку «ASR QC» (опційно)");
        }
        let Some(asr) = state.asr.clone() else {
            return body_error(&state, StatusCode::SERVICE_UNAVAILABLE, "ASR QC не завантажено: вкажіть --asr-model-dir");
        };
        let (reference, wav) = {
            let s = state.studio.lock().unwrap_or_else(|e| e.into_inner());
            let Some(line) = s.lines.iter().find(|l| l.id == form.id) else {
                return body_error(&state, StatusCode::BAD_REQUEST, "немає репліки з таким id");
            };
            let Some(take) = line.active_take.clone() else {
                return body_error(&state, StatusCode::BAD_REQUEST, "спершу синтезуйте тейк репліки");
            };
            let wav = state
                .audio_cache
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .get(&take)
                .map(|b| b.to_vec());
            (line.text.clone(), wav)
        };
        let Some(wav) = wav else {
            return body_error(&state, StatusCode::NOT_FOUND, "аудіо тейка не знайдено в кеші");
        };
        let res = tokio::task::spawn_blocking(move || -> Result<QcView> {
            let mut reader = hound::WavReader::new(std::io::Cursor::new(&wav))?;
            let spec = reader.spec();
            if spec.channels != 1 || spec.sample_format != hound::SampleFormat::Int || spec.bits_per_sample != 16 {
                bail!("ASR QC очікує mono PCM16 WAV");
            }
            let samples = reader
                .samples::<i16>()
                .map(|s| s.map(|v| v as f32 / 32768.0))
                .collect::<std::result::Result<Vec<_>, _>>()?;
            let out = asr.transcribe_samples(&samples, spec.sample_rate as i32);
            Ok(QcView::new(
                reference.clone(),
                out.text.clone(),
                lilstudio_asr::cer(&reference, &out.text),
                lilstudio_asr::wer(&reference, &out.text),
                out.audio_seconds,
                out.rtf,
            ))
        })
        .await;
        match res {
            Ok(Ok(qc)) => {
                let mut view = body_view(&state, String::new());
                view.status = format!("ASR QC: CER {:.3} · WER {:.3}", qc.cer, qc.wer);
                view.qc_result = Some(qc.clone());
                {
                    let mut s = state.studio.lock().unwrap_or_else(|e| e.into_inner());
                    s.qc_result = Some(qc);
                }
                view.into_response()
            }
            Ok(Err(e)) => {
                error!(error = %e, "ASR QC failed");
                body_error(&state, StatusCode::INTERNAL_SERVER_ERROR, &e.to_string())
            }
            Err(e) => body_error(&state, StatusCode::INTERNAL_SERVER_ERROR, &format!("задача ASR QC впала: {e}")),
        }
    }
    #[cfg(not(feature = "sherpa"))]
    {
        let _ = form;
        body_error(&state, StatusCode::SERVICE_UNAVAILABLE, "збірку завершено без feature `sherpa` — ASR QC недоступний")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_sentences_and_role_prefixes() {
        let lines = split_lines(
            "Іван: Привіт! Як справи?\n[Марія] Добре, дякую. Замок на горі і замок на дверях.",
            &[],
        );
        assert_eq!(lines.len(), 4);
        assert_eq!(lines[0].role.as_deref(), Some("Іван"));
        assert_eq!(lines[0].text, "Привіт!");
        assert_eq!(lines[1].text, "Як справи?");
        assert_eq!(lines[2].role.as_deref(), Some("Марія"));
        assert_eq!(lines[3].text, "Замок на горі і замок на дверях.");
    }

    #[test]
    fn splits_chapters_by_headings() {
        let chapters = split_chapters("# Розділ 1\nПерший.\n## Розділ 2\nДругий.");
        assert_eq!(chapters.len(), 2);
        assert_eq!(chapters[0].0, "Розділ 1");
        assert_eq!(chapters[1].1, "Другий.");
    }
}
