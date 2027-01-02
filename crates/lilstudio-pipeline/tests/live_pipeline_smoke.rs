//! Живий smoke для end-to-end пайплайна LilStudio (реальні ONNX-моделі).
//!
//! Запуск на сервері:
//!   LILSTUDIO_TTS_DIR=/root/liltts-service/models/liltts \
//!   LILSTUDIO_NORMALIZER_DIR=/root/liltts-service/models/lilnormalizer-uk/onnx \
//!   LILSTUDIO_STRESSOR_DIR=/root/liltts-service/models/lilstressor-uk \
//!   LILSTUDIO_STRESS_TRIE=/root/liltts-service/.venv/lib/python3.13/site-packages/ukrainian_word_stress/data/stress.trie \
//!   cargo test -p lilstudio-pipeline --test live_pipeline_smoke -- --nocapture

use lilstudio_pipeline::{Pipeline, SynthOptions};

#[test]
fn synth_smoke() {
    let Ok(tts_dir) = std::env::var("LILSTUDIO_TTS_DIR") else {
        eprintln!("skip: LILSTUDIO_TTS_DIR not set");
        return;
    };
    let norm = std::env::var("LILSTUDIO_NORMALIZER_DIR").ok();
    let stressor = std::env::var("LILSTUDIO_STRESSOR_DIR").ok();
    let trie = std::env::var("LILSTUDIO_STRESS_TRIE").ok();

    let p = Pipeline::open(
        &tts_dir,
        norm.as_deref(),
        stressor.as_deref(),
        trie.as_deref(),
        2,
    )
    .unwrap();

    let mut opts = SynthOptions::default();
    opts.voice = "Boyd".into();
    let wav = p
        .synthesize_wav(
            "Привіт! Сьогодні 12.05.2026, вартість 21 гривня. Замок на горі і замок на дверях. [speed=0.8]Повільніше.[/speed]",
            &opts,
        )
        .unwrap();
    assert!(wav.len() > 44, "wav too small");
    assert_eq!(&wav[0..4], b"RIFF");
    assert_eq!(&wav[8..12], b"WAVE");
    // 24kHz mono PCM16 => bytes per second = 48000, expect > 2 seconds
    let pcm_bytes = wav.len() - 44;
    let seconds = pcm_bytes as f32 / 48000.0;
    eprintln!("wav bytes={} pcm_seconds={seconds:.2}", wav.len());
    assert!(seconds > 2.0, "audio too short: {seconds}s");
}

/// Паритет із референсом `liltts-service` / HF Space на тексті зі сполучником «й».
/// Перевіряє: один наголос на слово (без подвійних від trie) та наявність фонеми `j`.
#[test]
fn reference_phoneme_parity_with_y_and_context_stress() {
    let Ok(tts_dir) = std::env::var("LILSTUDIO_TTS_DIR") else {
        eprintln!("skip: LILSTUDIO_TTS_DIR not set");
        return;
    };
    let norm_dir = std::env::var("LILSTUDIO_NORMALIZER_DIR").ok();
    let stressor_dir = std::env::var("LILSTUDIO_STRESSOR_DIR").ok();
    let trie_path = std::env::var("LILSTUDIO_STRESS_TRIE").ok();

    let text = "Повітря над старим городищем пахло змішаним запахом горілого пластику, мокрого попелу та чогось давнього — прілого дерева й заліза, що іржавіло століттями. Тарас лежав долілиць у холодному мулі між двома розбитими бетонними плитами.";
    let expected = [
        // Референсний Python: lilnormalizer -> lilstressor.stress -> liltts.ukrainian.normalize -> phonemize
        "<bos> p ɔ ʋʲ i tʲ rʲ ɑ <sp> n ɑ d <sp> s t ɑ r ɪ m <sp> ɦ ɔ r ɔ d ɪ ʃ t͡ʃ ɛ m <sp> p ɑ x l ɔ <sp> zʲ mʲ i ʃ ɑ n ɪ m <sp> z ɑ p ɑ x ɔ m <sp> ɦ ɔ rʲ i l ɔ ɦ ɔ <sp> p l ɑ s t ɪ k u , m ɔ k r ɔ ɦ ɔ <sp> p ɔ p ɛ l u <sp> t ɑ <sp> t͡ʃ ɔ ɦ ɔ sʲ <sp> d ɑ u̯ nʲ ɔ ɦ ɔ — p rʲ i l ɔ ɦ ɔ <sp> d ɛ r ɛ ʋ ɑ <sp> j <sp> z ɑ lʲ i z ɑ , ʃ t͡ʃ ɔ <sp> i r ʒ ɑ ʋʲ i l ɔ <sp> s t ɔ lʲ i tʲː ɑ m ɪ . <eos>",
        "<bos> t ɑ r ɑ s <sp> l ɛ ʒ ɑ u̯ <sp> d ɔ lʲ i l ɪ t͡sʲ <sp> u <sp> x ɔ l ɔ d n ɔ m u <sp> m u lʲ i <sp> mʲ i ʒ <sp> d w ɔ m ɑ <sp> r ɔ z b ɪ t ɪ m ɪ <sp> b ɛ t ɔ nː ɪ m ɪ <sp> p l ɪ t ɑ m ɪ . <eos>",
    ];

    let meta = lilstudio_infer::LilttsMeta::from_file(format!("{tts_dir}/model.json")).unwrap();
    let verbalized = norm_dir
        .as_deref()
        .map(|d| lilstudio_normalizer::OnnxNormalizer::open(d, 1).unwrap().normalize(text).unwrap())
        .unwrap_or_else(|| text.to_string());
    let stressor = stressor_dir.as_deref().map(|d| lilstudio_stress::OnnxStressor::open(d, 1).unwrap());
    let trie = trie_path.as_deref().map(|p| lilstudio_stress::StressTrie::open(p).unwrap());
    let stressed = lilstudio_stress::stress_text(&verbalized, stressor.as_ref(), trie.as_ref()).unwrap();
    // Кожне слово має не більше одного знака наголосу (на відміну від подвійного trie поверх ONNX).
    assert_eq!(stressed.matches('\u{0301}').count(), 26, "{stressed}");

    let re = fancy_regex::Regex::new(r"(?<=[.!?…])\s+").unwrap();
    let mut sent_idx = 0;
    for sent in re.split(&stressed) {
        let sent = sent.unwrap().trim();
        if sent.is_empty() { continue; }
        let norm = lilstudio_text::normalize::normalize(sent);
        let ph = lilstudio_text::g2p::phonemize(&norm, None::<&fn(&str) -> Option<String>>).unwrap();
        let syms = ph.ids.iter().map(|&i| meta.symbols[i as usize].as_str()).collect::<Vec<_>>().join(" ");
        assert_eq!(syms, expected[sent_idx], "sentence {sent_idx}: {sent}");
        sent_idx += 1;
    }
    assert_eq!(sent_idx, 2);
    eprintln!("reference_phoneme_parity_with_y_and_context_stress OK (incl. `j`, 26 single stress marks)");
}
