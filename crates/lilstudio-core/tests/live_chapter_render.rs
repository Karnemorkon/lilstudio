//! Живий smoke Етапу 3: `.speechproj` -> рендер глави liltts -> експорт MP3.
//!
//! Запуск на сервері з вагами:
//!   LILSTUDIO_MODELS_DIR=/root/liltts-service/models \
//!   LILSTUDIO_STRESS_TRIE=/root/liltts-service/.venv/lib/python3.13/site-packages/ukrainian_word_stress/data/stress.trie \
//!   cargo test -p lilstudio-core --test live_chapter_render -- --nocapture

use std::io::BufWriter;

use lilstudio_core::{
    model_identity,
    projects::{Chapter, Project, ProjectStore},
    render_chapter, RenderOpts, MODEL_ID,
};
use lilstudio_export::{
    ExportChapter, ExportFormat, ExportInput, ExportMetadata, NoopObserver,
};
use lilstudio_pipeline::Pipeline;

#[test]
fn project_render_and_export() {
    let Ok(models_dir) = std::env::var("LILSTUDIO_MODELS_DIR") else {
        eprintln!("skip: LILSTUDIO_MODELS_DIR not set");
        return;
    };
    let models = std::path::Path::new(&models_dir);
    let tts_dir = models.join("liltts");
    let norm = models.join("lilnormalizer-uk/onnx");
    let stressor = models.join("lilstressor-uk");
    let trie = std::env::var("LILSTUDIO_STRESS_TRIE").ok();

    let pipeline = Pipeline::open(&tts_dir, Some(&norm), Some(&stressor), trie.as_deref(), 2)
        .expect("open pipeline");
    let identity = model_identity(&tts_dir, &pipeline.tts().meta).expect("model identity");
    assert_eq!(identity.id, MODEL_ID);
    assert_eq!(identity.sample_rate, 24_000);
    assert_eq!(identity.voice_dim, pipeline.tts().meta.voices.len());

    let tmp = std::env::temp_dir().join(format!("lilstudio-core-smoke-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    let store = ProjectStore::new(tmp.join("projects")).unwrap();
    let mut project = Project::new("Тестова книга LilStudio");
    project.settings.voice = Some("Boyd".into());
    project.chapters.push(Chapter::new(
        0,
        "Розділ 1",
        "Привіт! Замок на горі і замок на дверях. Сьогодні 12.05.2026.",
    ));
    project.validate().unwrap();
    store.create(&project).unwrap();

    let chapter = &project.chapters[0];
    let opts = RenderOpts::from_project(&project);
    let rendered = render_chapter(&pipeline, &tts_dir, &project, chapter, &opts).unwrap();
    assert_eq!(&rendered.wav[0..4], b"RIFF");
    assert!(rendered.duration_ms > 1000);
    assert_eq!(rendered.identity, identity);

    let wav_path = store.save_chapter_audio(&project.id, 0, &rendered.wav).unwrap();
    project.chapters[0].mark_completed(
        rendered.wav.len() as u64,
        rendered.duration_ms,
        None,
        Vec::new(),
        Some(identity.clone()),
    );
    store.save(&mut project).unwrap();
    let loaded = store.load(&project.id).unwrap().unwrap();
    assert_eq!(loaded.chapters[0].model.as_ref().unwrap().id, MODEL_ID);

    let mut mp3 = BufWriter::new(std::fs::File::create(tmp.join("book.mp3")).unwrap());
    let summary = lilstudio_export::export_book(
        &ExportInput {
            format: ExportFormat::Mp3,
            bitrate_kbps: 0,
            metadata: ExportMetadata {
                title: loaded.title.clone(),
                author: loaded.author.clone(),
                language: loaded.language.clone(),
                ..Default::default()
            },
            cover: None,
            chapters: vec![ExportChapter {
                index: 0,
                title: loaded.chapters[0].title.clone(),
                wav_path,
                cues: Vec::new(),
            }],
        },
        &mut mp3,
        &mut NoopObserver,
    )
    .unwrap();
    assert!(summary.bytes_written > 1000);
    assert_eq!(summary.chapters.len(), 1);
    eprintln!(
        "live_chapter_render: wav={}ms mp3={}bytes fingerprint={}",
        rendered.duration_ms,
        summary.bytes_written,
        &rendered.fingerprint[..12]
    );
    let _ = std::fs::remove_dir_all(&tmp);
}
