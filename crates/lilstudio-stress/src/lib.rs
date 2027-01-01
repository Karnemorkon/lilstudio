//! Український наголос: `lilstressor-uk` (ONNX, v22) + словник `stress.trie` (MARISA).
//!
//! Жодного Python у рантаймі. Порядок: нейронний стресор для контекстних омографів,
//! потім лексикон `stress.trie` для слів поза словником/при збігу, потім користувацький
//! словник наголосів (`stress_user.txt`).

pub mod onnx;
pub mod trie;
pub mod vocab;

pub use onnx::{decode_chunk_logits, OnnxStressor};
pub use trie::StressTrie;

use anyhow::Result;

/// Визначити наголос у вже вербалізованому тексті.
///
/// Якщо доступний `OnnxStressor`, використовуємо його (він розв'язує омографи за контекстом),
/// інакше — лексикон `stress.trie` (fallback для легких/автономних збірок).
pub fn stress_text(
    text: &str,
    stressor: Option<&OnnxStressor>,
    lexicon: Option<&StressTrie>,
) -> Result<String> {
    if let Some(s) = stressor {
        let stressed = s.stress_text(text)?;
        // Лексикон може виправити рідкісні слова, які нейромодель пропустила.
        if let Some(trie) = lexicon {
            return Ok(trie.apply_missing(&stressed));
        }
        return Ok(stressed);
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
