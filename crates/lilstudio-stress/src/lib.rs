//! Український наголос: `lilstressor-uk` (ONNX, v22) + словник `stress.trie` (MARISA).
//!
//! Жодного Python у рантаймі. Порядок: нейронний стресор для контекстних омографів
//! (паритет із референсом `lilstressor.stress`), лексикон `stress.trie` — fallback
//! для легких/автономних збірок без ONNX, потім користувацький словник
//! наголосів (`stress_user.txt`) у `lilstudio-pipeline`.

pub mod onnx;
pub mod trie;
pub mod vocab;

pub use onnx::{decode_chunk_logits, OnnxStressor};
pub use trie::StressTrie;

use anyhow::Result;

/// Визначити наголос у вже вербалізованому тексті.
///
/// Якщо доступний `OnnxStressor`, використовуємо лише його: він розв'язує омографи
/// за контекстом і ставить один `U+0301` після наголошеної голосної. Застосування
/// `stress.trie` поверх уже позначеного тексту додало б другі наголоси й порушило
/// паритет із `liltts-service` / HF Space.
pub fn stress_text(
    text: &str,
    stressor: Option<&OnnxStressor>,
    lexicon: Option<&StressTrie>,
) -> Result<String> {
    if let Some(s) = stressor {
        return s.stress_text(text);
    }
    if let Some(trie) = lexicon {
        return Ok(trie.apply(text));
    }
    Ok(text.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn without_models_text_unchanged() {
        assert_eq!(stress_text("Привіт світе", None, None).unwrap(), "Привіт світе");
    }
}
