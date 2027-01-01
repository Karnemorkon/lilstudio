//! Ручні наголоси (`+`, `´`/U+0301, `ˈ`/U+02C8) та словник `stress_user.txt`.
//!
//! Внутрішній канон фронтенду `liltts`: знак `ˈ` **після** наголошеної голосної
//! (`каˈва`, `замоˈк`). Записи `stress_user.txt` у форматі `ка+ва` мають
//! найвищий пріоритет над автоматичним наголошувачем.

use std::collections::HashMap;
use std::path::Path;

use anyhow::{Context, Result};

pub const STRESS: char = 'ˈ';
pub const ACUTE: char = '\u{0301}';
pub const PLUS: char = '+';
pub const VOWEL_LETTERS: &[char] =
    &['а', 'е', 'є', 'и', 'і', 'ї', 'о', 'у', 'ю', 'я'];

fn is_vowel(c: char) -> bool {
    matches!(
        c.to_lowercase().next(),
        Some('а' | 'е' | 'є' | 'и' | 'і' | 'ї' | 'о' | 'у' | 'ю' | 'я')
    )
}

/// Нормалізувати один маркер у слові до канону `ˈ` після наголошеної голосної.
/// Повертає `(нормалізоване_слово, чи_був_ручний_наголос)`.
pub fn normalize_word_marks(word: &str) -> (String, bool) {
    let chars: Vec<char> = word.chars().collect();
    let mut out = String::with_capacity(word.len());
    let mut explicit = false;
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        match c {
            PLUS | ACUTE | '´' | STRESS => {
                // Символ після голосної: ка+ва / ка́ва / каˈва.
                if let Some(prev) = out.chars().rev().find(|c| c.is_alphabetic()) {
                    if is_vowel(prev) {
                        out.push(STRESS);
                        explicit = true;
                        i += 1;
                        continue;
                    }
                }
                // Символ перед голосною (к+ава, ˈкава, ´кава): перенести на наступну голосну.
                if let Some(pos) = chars[i + 1..].iter().position(|&nc| is_vowel(nc)) {
                    let target = i + 1 + pos;
                    for &nc in &chars[i + 1..=target] {
                        out.push(nc);
                    }
                    out.push(STRESS);
                    explicit = true;
                    i = target + 1;
                    continue;
                }
                // Немає голосної після маркера — ігноруємо маркер.
                i += 1;
            }
            _ => {
                out.push(c);
                i += 1;
            }
        }
    }
    (out, explicit)
}

/// Словник користувацьких наголосів: ключ = слово без наголосу (нижній регістр),
/// значення = слово з канонічним `ˈ` після наголошеної голосної.
#[derive(Debug, Clone, Default)]
pub struct StressUser {
    entries: HashMap<String, String>,
}

impl StressUser {
    pub fn from_str(text: &str) -> Self {
        let mut entries = HashMap::new();
        for line in text.lines() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let raw = line.split('#').next().unwrap_or(line).trim();
            let (norm, explicit) = normalize_word_marks(raw);
            if !explicit {
                continue;
            }
            let key = norm.replace(STRESS, "").to_lowercase();
            if key.is_empty() {
                continue;
            }
            entries.insert(key, norm);
        }
        Self { entries }
    }

    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("read stress_user.txt {}", path.display()))?;
        Ok(Self::from_str(&text))
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Застосувати словник до слова (з урахуванням ручного наголосу в тексті).
    /// Ручний наголос у тексті має пріоритет над словником; словник — над авто.
    pub fn resolve(&self, word: &str) -> (String, bool) {
        let (normalized, explicit) = normalize_word_marks(word);
        if explicit {
            return (normalized, true);
        }
        let key = normalized.to_lowercase();
        match self.entries.get(&key) {
            Some(marked) => (marked.clone(), true),
            None => (normalized, false),
        }
    }

    /// Додати/оновити запис у словнику (для API/UI). Повертає канонічний рядок.
    pub fn upsert(&mut self, word: &str) -> Result<String> {
        let (norm, explicit) = normalize_word_marks(word.trim());
        if !explicit {
            anyhow::bail!("no stress mark found in `{word}` (expected e.g. `ка+ва`)");
        }
        let key = norm.replace(STRESS, "").to_lowercase();
        if key.is_empty() || !key.chars().any(|c| c.is_alphabetic()) {
            anyhow::bail!("invalid word `{word}`");
        }
        self.entries.insert(key.clone(), norm.clone());
        Ok(format!("{norm} # {key}"))
    }

    pub fn remove(&mut self, word: &str) -> bool {
        let key = word.trim().to_lowercase();
        self.entries.remove(&key).is_some()
    }

    pub fn to_file_text(&self) -> String {
        let mut lines = vec![
            "# LilStudio stress_user.txt".to_string(),
            "# Формат: ка+ва (наголос після голосної); ваші записи мають пріоритет над автонаголосом.".to_string(),
        ];
        let mut keys: Vec<_> = self.entries.keys().cloned().collect();
        keys.sort();
        for key in keys {
            lines.push(self.entries[&key].clone());
        }
        lines.join("\n") + "\n"
    }
}

/// Нормалізувати ручні наголоси по всьому тексту (до нейронної нормалізації).
pub fn apply_manual_marks(text: &str, dict: &StressUser) -> (String, bool) {
    let mut out = String::with_capacity(text.len() + 16);
    let mut any_explicit = false;
    for token in text.split_inclusive(|c: char| c.is_whitespace()) {
        let (word, ws) = match token.strip_suffix(|c: char| c.is_whitespace()) {
            Some(w) => (w, &token[w.len()..]),
            None => (token, ""),
        };
        let (resolved, explicit) = dict.resolve(word);
        if explicit {
            any_explicit = true;
        }
        out.push_str(&resolved);
        out.push_str(ws);
    }
    (out, any_explicit)
}

/// Заповнити наголоси у словах без явної мітки за допомогою резолвера
/// (наприклад, `lilstressor-uk` + `stress.trie`).
///
/// Резолвер отримує слово без наголосу (кирилиця + апостроф) і повертає слово
/// з канонічним `ˈ` після наголошеної голосної, або `None`.
pub fn apply_auto_stress<F>(text: &str, resolver: &F) -> String
where
    F: Fn(&str) -> Option<String>,
{
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len() + 32);
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if c.is_alphabetic() || c == '\'' || c == STRESS {
            let start = i;
            while i < chars.len()
                && (chars[i].is_alphabetic() || chars[i] == '\'' || chars[i] == STRESS)
            {
                i += 1;
            }
            let word: String = chars[start..i].iter().collect();
            if word.contains(STRESS) {
                let (norm, _) = normalize_word_marks(&word);
                out.push_str(&norm);
            } else {
                match resolver(&word) {
                    Some(marked) => {
                        let (norm, explicit) = normalize_word_marks(&marked);
                        out.push_str(if explicit { &norm } else { &word });
                    }
                    None => out.push_str(&word),
                }
            }
        } else {
            out.push(c);
            i += 1;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_all_marker_styles() {
        assert_eq!(normalize_word_marks("ка+ва").0, "каˈва");
        assert_eq!(normalize_word_marks("ка́ва").0, "каˈва");
        assert_eq!(normalize_word_marks("ка´ва").0, "каˈва");
        assert_eq!(normalize_word_marks("заˈмок").0, "заˈмок");
        assert_eq!(normalize_word_marks("замоˈк").0, "замоˈк");
        assert_eq!(normalize_word_marks("к+ава").0, "каˈва");
        assert!(normalize_word_marks("к+ава").1);
        assert!(!normalize_word_marks("кава").1);
    }

    #[test]
    fn user_dict_overrides_auto_and_manual_wins() {
        let d = StressUser::from_str("# comment\nка+ва\nзам+ок\n");
        assert_eq!(d.len(), 2);
        assert_eq!(d.resolve("кава"), ("каˈва".into(), true));
        assert_eq!(d.resolve("КАВА"), ("каˈва".into(), true));
        assert_eq!(d.resolve("замо+к"), ("замоˈк".into(), true));
    }

    #[test]
    fn upsert_and_serialize() {
        let mut d = StressUser::default();
        let line = d.upsert("ка+ва").unwrap();
        assert!(line.contains("каˈва"));
        assert!(d.to_file_text().contains("каˈва"));
        assert!(d.remove("кава"));
        assert!(d.is_empty());
    }
}
