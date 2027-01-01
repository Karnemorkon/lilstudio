//! Верхній рівень текстового фронтенду LilStudio:
//! ручні наголоси → `stress_user.txt` → автонаголос (`lilstressor-uk` / `stress.trie`)
//! → нормалізація → G2P → `[speed=...]` вектор швидкості.

use std::sync::Arc;

use anyhow::{bail, Result};
use lilstudio_infer::{build_speed_vector, SpeedSpan, SpeedSpec};

use crate::g2p::{phonemize, Phonemes, END, START};
use crate::normalize::{normalize_with, Lexicon};
use crate::stress_dict::{apply_auto_stress, StressUser, STRESS};

/// Постачальник контекстного наголосу (наприклад, `lilstressor-uk` ONNX + `stress.trie`).
/// Отримує слово без наголосу і повертає слово з `ˈ` після наголошеної голосної.
pub trait AutoStress: Send + Sync {
    fn stress_word(&self, word: &str) -> Option<String>;
}

impl<F> AutoStress for F
where
    F: Fn(&str) -> Option<String> + Send + Sync,
{
    fn stress_word(&self, word: &str) -> Option<String> {
        self(word)
    }
}

pub struct Frontend {
    pub stress_user: StressUser,
    pub lexicon: Lexicon,
    pub auto_stress: Option<Arc<dyn AutoStress>>,
}

impl Default for Frontend {
    fn default() -> Self {
        Self {
            stress_user: StressUser::default(),
            lexicon: Lexicon::new(),
            auto_stress: None,
        }
    }
}

impl Frontend {
    pub fn new(
        stress_user: StressUser,
        lexicon: Lexicon,
        auto_stress: Option<Arc<dyn AutoStress>>,
    ) -> Self {
        Self {
            stress_user,
            lexicon,
            auto_stress,
        }
    }

    /// Підготувати текст до інференсу: токени, наголоси, вектор швидкості.
    pub fn prepare(&self, text: &str, base_speed: f32) -> Result<Prepared> {
        let segments = parse_speed_tags(text)?;
        if segments.is_empty() {
            bail!("empty text");
        }
        let mut phonemes = Phonemes::default();
        let ids = crate::g2p::symbol_id_map();
        phonemes.append(&ids, START, 0);
        let mut spans = Vec::new();

        for seg in segments {
            let ph = self.prepare_piece(&seg.text)?.ph;
            // `<bos>` і `<eos>` кожного шматка не потрібні всередині єдиної послідовності.
            let inner = ph
                .symbols
                .iter()
                .enumerate()
                .filter(|(_, s)| s.as_str() != START && s.as_str() != END);
            let start = phonemes.ids.len();
            for (idx, sym) in inner {
                phonemes.symbols.push(sym.clone());
                phonemes.ids.push(ph.ids[idx]);
                phonemes.stress.push(ph.stress[idx]);
            }
            phonemes.unknown.extend(ph.unknown);
            phonemes.marks.extend(ph.marks);
            if let Some(factor) = seg.factor {
                let end = phonemes.ids.len();
                if end > start {
                    spans.push(SpeedSpan { start, end, factor });
                }
            }
        }
        phonemes.append(&ids, END, 0);

        if phonemes.ids.len() <= 2 {
            bail!("nothing to pronounce after text processing");
        }
        let speed = if spans.is_empty() {
            SpeedSpec::Uniform(base_speed)
        } else {
            SpeedSpec::PerToken(build_speed_vector(phonemes.ids.len(), base_speed, &spans)?)
        };
        Ok(Prepared { phonemes, speed })
    }

    fn prepare_piece(&self, text: &str) -> Result<PreparedPiece> {
        let (marked, _) = crate::stress_dict::apply_manual_marks(text, &self.stress_user);
        // Явні маркери в тексті мають пріоритет; далі — автонаголос для решти слів,
        // потім — остаточний словник користувача.
        let with_marks = match &self.auto_stress {
            Some(stressor) => apply_auto_stress(&marked, &|w: &str| stressor.stress_word(w)),
            None => marked,
        };
        let (with_marks, _) = crate::stress_dict::apply_manual_marks(&with_marks, &self.stress_user);
        let clean = normalize_with(&with_marks, None, Some(&self.lexicon));
        let ph = phonemize(&clean, None::<&fn(&str) -> Option<String>>)?;
        Ok(PreparedPiece { ph })
    }

    /// Простий шлях без `[speed=...]` розмітки.
    pub fn phonemes(&self, text: &str) -> Result<Phonemes> {
        Ok(self.prepare_piece(text)?.ph)
    }
}

pub struct Prepared {
    pub phonemes: Phonemes,
    pub speed: SpeedSpec,
}

struct PreparedPiece {
    ph: Phonemes,
}

#[derive(Debug, Clone)]
pub struct Segment {
    pub text: String,
    /// Множник швидкості з `[speed=...]` (вкладений ϵ).
    pub factor: Option<f32>,
}

/// Розібрати `[speed=0.7]...[/speed]` у лінійні сегменти з добутком вкладених множників.
/// Невідкриті теги або невідомі теги повертають помилку.
pub fn parse_speed_tags(text: &str) -> Result<Vec<Segment>> {
    fn active(stack: &[f32]) -> Option<f32> {
        if stack.is_empty() {
            None
        } else {
            Some(stack.iter().product())
        }
    }
    fn push_seg(out: &mut Vec<Segment>, text: String, factor: Option<f32>) {
        if text.is_empty() {
            return;
        }
        if let Some(last) = out.last_mut() {
            if last.factor == factor {
                last.text.push_str(&text);
                return;
            }
        }
        out.push(Segment { text, factor });
    }

    let mut out: Vec<Segment> = Vec::new();
    let mut stack: Vec<f32> = Vec::new();
    let mut rest = text;
    loop {
        let next_open = rest.find("[speed=");
        let next_close = rest.find("[/speed]");
        let cut = match (next_open, next_close) {
            (Some(o), Some(c)) => Some((o.min(c), o < c)),
            (Some(o), None) => Some((o, true)),
            (None, Some(c)) => Some((c, false)),
            (None, None) => None,
        };
        let Some((pos, is_open)) = cut else {
            push_seg(&mut out, rest.to_string(), active(&stack));
            break;
        };
        push_seg(&mut out, rest[..pos].to_string(), active(&stack));
        rest = &rest[pos..];
        if is_open {
            rest = &rest["[speed=".len()..];
            let Some(close) = rest.find(']') else {
                bail!("unclosed [speed=...] tag");
            };
            let factor: f32 = rest[..close]
                .trim()
                .parse()
                .map_err(|_| anyhow::anyhow!("invalid speed value `{}`", &rest[..close]))?;
            if !factor.is_finite() || !(0.25..=4.0).contains(&factor) {
                bail!("speed factor must be within [0.25, 4.0], got {factor}");
            }
            stack.push(factor);
            rest = &rest[close + 1..];
        } else {
            if stack.pop().is_none() {
                bail!("unexpected [/speed] tag");
            }
            rest = &rest["[/speed]".len()..];
        }
    }
    if !stack.is_empty() {
        bail!("unclosed [speed=...] tag");
    }
    Ok(out)
}

/// Видалити `*...*` (логічний наголос) та інші непідтримувані теги.
/// Ця ONNX-модель не має входу `focus`, тому `*...*` не змінює фонем.
pub fn strip_unsupported_markup(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut in_star = false;
    for c in text.chars() {
        if c == '*' {
            in_star = !in_star;
            continue;
        }
        out.push(c);
    }
    let _ = in_star;
    out.replace('\u{e000}', "")
}

/// Перевірити, чи текст містить ручний наголос (`+`, `´`, `U+0301`, `ˈ`).
pub fn has_manual_stress(text: &str) -> bool {
    text.contains(STRESS)
        || text.contains('+')
        || text.contains('´')
        || text.contains('\u{0301}')
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_speed_tags() {
        let segs = parse_speed_tags("Привіт [speed=0.7]повільніше[/speed] світ").unwrap();
        assert_eq!(segs.len(), 3);
        assert_eq!(segs[0].text.trim(), "Привіт");
        assert_eq!(segs[1].factor, Some(0.7));
        assert_eq!(segs[2].factor, None);
    }

    #[test]
    fn rejects_unclosed_speed_tag() {
        assert!(parse_speed_tags("[speed=0.7]привіт").is_err());
    }

    #[test]
    fn frontend_produces_valid_phonemes() {
        let f = Frontend::default();
        let p = f.phonemes("Привіт, ка+ва!").unwrap();
        assert_eq!(p.symbols[0], START);
        assert_eq!(p.symbols.last().unwrap(), END);
        assert_eq!(p.ids.len(), p.stress.len());
    }
}
