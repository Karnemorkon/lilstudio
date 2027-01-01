//! Тонкий `egui`-клієнт до локального (або віддаленого) `lilstudio-server`.

use std::io::Read;
use std::sync::mpsc::{self, Receiver, Sender};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use eframe::egui;
use serde::Deserialize;

#[derive(Debug, Deserialize)]
struct VoicesOut {
    voices: Vec<String>,
    #[serde(default)]
    default: String,
}

const STYLES: &[(&str, &str)] = &[
    ("", "нейтральна"),
    ("excited", "захват"),
    ("angry", "злість"),
    ("happy", "радість"),
    ("annoyed", "роздратування"),
    ("sad", "сум"),
    ("surprised", "подив"),
    ("thoughtful", "задума"),
    ("curious", "цікавість"),
    ("whispers", "шепіт"),
    ("shouting", "крик"),
    ("sarcastic", "сарказм"),
    ("laughing", "сміх"),
];

struct SynthJob {
    base_url: String,
    agent: ureq::Agent,
    input: String,
    voice: String,
    style: &'static str,
    style_label: &'static str,
    speed: f32,
}

struct SynthDone {
    wav: Result<Vec<u8>, String>,
    voice: String,
    style_label: &'static str,
}

pub struct StudioApp {
    base_url: String,
    agent: ureq::Agent,
    tx: Sender<SynthJob>,
    rx: Receiver<SynthDone>,
    busy: bool,
    voices: Vec<String>,
    voice: usize,
    style_idx: usize,
    speed: f32,
    input: String,
    save_path: String,
    status: String,
    error: String,
    last_wav: Option<Vec<u8>>,
}

impl StudioApp {
    pub fn new(base_url: String) -> Self {
        let (tx, jobs_rx) = mpsc::channel::<SynthJob>();
        let (done_tx, rx) = mpsc::channel::<SynthDone>();
        std::thread::spawn(move || {
            while let Ok(job) = jobs_rx.recv() {
                let done = SynthDone {
                    wav: synthesize_wav(&job),
                    voice: job.voice,
                    style_label: job.style_label,
                };
                if done_tx.send(done).is_err() {
                    break;
                }
            }
        });
        let mut app = Self {
            base_url,
            agent: ureq::AgentBuilder::new()
                .timeout(Duration::from_secs(180))
                .build(),
            tx,
            rx,
            busy: false,
            voices: Vec::new(),
            voice: 0,
            style_idx: 0,
            speed: 1.0,
            input: "Привіт! Замок на горі і замок на дверях.".into(),
            save_path: "lilstudio.wav".into(),
            status: String::new(),
            error: String::new(),
            last_wav: None,
        };
        if let Err(e) = app.refresh_voices() {
            app.error = e.to_string();
        }
        app
    }

    fn refresh_voices(&mut self) -> anyhow::Result<()> {
        let out: VoicesOut = self
            .agent
            .get(&format!("{}/api/voices", self.base_url))
            .call()?
            .into_json()?;
        if let Some(idx) = out.voices.iter().position(|v| *v == out.default) {
            self.voice = idx;
        }
        self.voices = out.voices;
        self.status = format!(
            "Сервер: {} · голосів: {}",
            self.base_url,
            self.voices.len()
        );
        Ok(())
    }

    fn synthesize(&mut self) {
        if self.busy {
            return;
        }
        self.error.clear();
        self.status = "Синтез…".into();
        self.busy = true;
        let (style, style_label) = STYLES[self.style_idx];
        let job = SynthJob {
            base_url: self.base_url.clone(),
            agent: self.agent.clone(),
            input: self.input.clone(),
            voice: self.voices.get(self.voice).cloned().unwrap_or_else(|| "Siren".into()),
            style,
            style_label,
            speed: self.speed,
        };
        if self.tx.send(job).is_err() {
            self.busy = false;
            self.error = "потік синтезу зупинено".into();
            self.status.clear();
        }
    }

    fn poll_result(&mut self) {
        match self.rx.try_recv() {
            Ok(done) => {
                self.busy = false;
                match done.wav {
                    Ok(wav) => {
                        let seconds = wav.len().saturating_sub(44) as f32 / 48_000.0;
                        self.last_wav = Some(wav);
                        self.save_path = default_wav_name();
                        self.status = format!(
                            "Готово: {seconds:.2} с · {} · {}",
                            done.voice, done.style_label
                        );
                    }
                    Err(e) => {
                        self.error = e;
                        self.status.clear();
                    }
                }
            }
            Err(mpsc::TryRecvError::Empty) => {}
            Err(mpsc::TryRecvError::Disconnected) => {
                self.busy = false;
                self.error = "потік синтезу зупинено".into();
                self.status.clear();
            }
        }
    }

    fn save_wav(&mut self) {
        self.error.clear();
        let Some(wav) = &self.last_wav else {
            self.error = "спершу згенеруйте WAV".into();
            return;
        };
        match std::fs::write(&self.save_path, wav) {
            Ok(()) => self.status = format!("Збережено: {}", self.save_path),
            Err(e) => self.error = format!("не вдалося зберегти: {e}"),
        }
    }
}

impl eframe::App for StudioApp {
    fn ui(&mut self, root: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.poll_result();
        if self.busy {
            root.ctx().request_repaint_after(Duration::from_millis(100));
        }
        egui::Panel::top("top").show(root, |ui| {
            ui.horizontal(|ui| {
                ui.heading("LilStudio");
                ui.label("український емоційний TTS · Rust-only, без клонування голосу");
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.button("Оновити голоси").clicked() {
                        if let Err(e) = self.refresh_voices() {
                            self.error = e.to_string();
                        }
                    }
                });
            });
        });

        egui::Panel::right("params")
            .resizable(true)
            .default_size(270.0)
            .show(root, |ui| {
                ui.heading("Параметри");
                ui.separator();
                ui.label("Голос");
                egui::ComboBox::from_id_salt("voice")
                    .selected_text(self.voices.get(self.voice).map(|s| s.as_str()).unwrap_or("—"))
                    .show_ui(ui, |ui| {
                        for (i, v) in self.voices.iter().enumerate() {
                            ui.selectable_value(&mut self.voice, i, v);
                        }
                    });
                ui.add_space(8.0);
                ui.label("Емоція");
                egui::ComboBox::from_id_salt("style")
                    .selected_text(STYLES[self.style_idx].1)
                    .show_ui(ui, |ui| {
                        for (i, (_, label)) in STYLES.iter().enumerate() {
                            ui.selectable_value(&mut self.style_idx, i, *label);
                        }
                    });
                ui.add_space(8.0);
                ui.label(format!("Швидкість: {:.2}x", self.speed));
                ui.add(egui::Slider::new(&mut self.speed, 0.25..=4.0));
                ui.separator();
                if ui
                    .add_sized([130.0, 32.0], egui::Button::new("Синтезувати"))
                    .clicked()
                {
                    self.synthesize();
                }
                if self.busy {
                    ui.spinner();
                    ui.label("Синтез…");
                }
                ui.add_space(8.0);
                ui.label("Зберегти WAV");
                ui.text_edit_singleline(&mut self.save_path);
                if ui.button("Зберегти…").clicked() {
                    self.save_wav();
                }
                ui.add_space(12.0);
                ui.small(format!("Локальний сервер: {}", self.base_url));
                ui.small("Мікси емоцій, наголоси й глави — у веб-студії /ui");
            });

        egui::CentralPanel::default().show(root, |ui| {
            ui.heading("Текст для озвучення");
            ui.add_space(6.0);
            ui.add(
                egui::TextEdit::multiline(&mut self.input)
                    .desired_rows(12)
                    .font(egui::TextStyle::Body)
                    .hint_text("Введіть український текст…"),
            );
            ui.add_space(10.0);
            if !self.status.is_empty() {
                ui.label(egui::RichText::new(&self.status).color(egui::Color32::from_rgb(80, 190, 120)));
            }
            if !self.error.is_empty() {
                ui.label(egui::RichText::new(&self.error).color(egui::Color32::from_rgb(230, 90, 90)));
            }
        });
    }
}

fn synthesize_wav(job: &SynthJob) -> Result<Vec<u8>, String> {
    let payload = serde_json::json!({
        "input": job.input,
        "voice": job.voice,
        "speed": job.speed,
        "style": job.style,
        "response_format": "wav",
    });
    let resp = job
        .agent
        .post(&format!("{}/v1/audio/speech", job.base_url))
        .set("Content-Type", "application/json")
        .send_json(&payload);
    match resp {
        Ok(r) => {
            let mut buf = Vec::new();
            r.into_reader()
                .read_to_end(&mut buf)
                .map_err(|e| format!("не вдалося прочитати WAV: {e}"))?;
            Ok(buf)
        }
        Err(ureq::Error::Status(code, r)) => Err(format!(
            "сервер {code}: {}",
            r.into_string().unwrap_or_default()
        )),
        Err(e) => Err(format!("запит не вдався: {e}")),
    }
}

fn default_wav_name() -> String {
    let ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0);
    format!("lilstudio-{ms}.wav")
}
