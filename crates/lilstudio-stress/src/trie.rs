//! Порт `ukrainian_word_stress/stressify_.py` (MIT): словник наголосів `stress.trie`
//! у форматі `marisa_trie.BytesTrie`, без Python у рантаймі.
//!
//! Значення зберігаються як `utf8(key) + 0xFF + payload`, де payload — байти позицій
//! наголосу (вставляємо `U+0301` ПЕРЕД цією позицією), розділені `0xFF` для
//! багатозначних записів із тегами частин мови.

use anyhow::{Context, Result};
use rsmarisa::{Agent, Trie};

use crate::vocab::{ACUTE, GRAVE};

const VALUE_SEP: u8 = 0xFF;
const POS_SEP: u8 = 0xFE;

pub struct StressTrie {
    trie: Trie,
}

impl StressTrie {
    /// mmap-завантаження `stress.trie` (~13 МБ, 2.9 млн слів).
    pub fn open(path: impl AsRef<std::path::Path>) -> Result<Self> {
        let path = path.as_ref();
        let mut trie = Trie::new();
        trie.mmap(path.to_str().context("non-UTF8 stress.trie path")?)
            .with_context(|| format!("mmap {}", path.display()))?;
        Ok(Self { trie })
    }

    /// Повернути позиції наголосу для слова (як у `_trie_value` + `on_ambiguity='first'`).
    pub fn positions(&self, word: &str) -> Option<Vec<usize>> {
        let mut values = self.lookup_values(word)?;
        // Якщо значень кілька (омографи), беремо перше (стратегія 'first').
        let value = values.drain(..).next()?;
        let entries = parse_dictionary_value(&value);
        let first = entries.into_iter().next()?;
        Some(first.1)
    }

    fn lookup_values(&self, word: &str) -> Option<Vec<Vec<u8>>> {
        let mut agent = Agent::new();
        for candidate in word_candidates(word) {
            let mut query = candidate.into_bytes();
            query.push(VALUE_SEP);
            agent.set_query_bytes(&query);
            let prefix_len = query.len();
            let mut res = Vec::new();
            while self.trie.predictive_search(&mut agent) {
                let key = agent.key().as_bytes();
                if key.len() > prefix_len && key[..prefix_len] == query[..] {
                    res.push(key[prefix_len..].to_vec());
                }
            }
            if !res.is_empty() {
                return Some(res);
            }
        }
        None
    }

    /// Розставити наголоси у тексті за словником (без нейромоделі).
    pub fn apply(&self, text: &str) -> String {
        let clean: String = text.chars().filter(|&c| c != ACUTE && c != GRAVE).collect();
        let mut positions = Vec::new();
        let chars: Vec<char> = clean.chars().collect();
        let n = chars.len();
        let mut i = 0;
        while i < n {
            if !is_word_char(chars[i]) {
                i += 1;
                continue;
            }
            let start = i;
            i += 1;
            while i < n {
                if is_word_char(chars[i]) {
                    i += 1;
                } else if is_apost_or_hyphen(chars[i]) && i + 1 < n && is_word_char(chars[i + 1]) {
                    i += 2;
                } else {
                    break;
                }
            }
            let word: String = chars[start..i].iter().collect();
            if let Some(pos) = self.positions(&word) {
                for p in pos {
                    if p <= (i - start) {
                        positions.push(start + p);
                    }
                }
            } else if word.contains('-') {
                // Складні слова типу «Київ-Львів»: наголос на кожну частину окремо.
                let mut offset = start;
                for part in word.split('-') {
                    if let Some(pos) = self.positions(part) {
                        for p in pos {
                            if p <= part.chars().count() {
                                positions.push(offset + p);
                            }
                        }
                    }
                    offset += part.chars().count() + 1;
                }
            }
        }
        insert_marks_before(&clean, &positions, ACUTE)
    }

    /// Додати наголоси лише до слів, що ще не мають жодного наголосу.
    pub fn apply_missing(&self, text: &str) -> String {
        let chars: Vec<char> = text.chars().collect();
        let n = chars.len();
        let mut positions = Vec::new();
        let mut i = 0;
        while i < n {
            if !is_word_char(chars[i]) {
                i += 1;
                continue;
            }
            let start = i;
            i += 1;
            let mut has_acute = false;
            while i < n {
                // Знак наголосу всередині слова не має розривати слово: інакше
                // вже позначене слово виглядає як «без наголосу» і отримує другий знак.
                if is_word_char(chars[i]) || chars[i] == ACUTE || chars[i] == GRAVE {
                    i += 1;
                } else if is_apost_or_hyphen(chars[i]) && i + 1 < n && is_word_char(chars[i + 1]) {
                    i += 2;
                } else {
                    break;
                }
            }
            let span: String = chars[start..i].iter().collect();
            for &c in chars[start..i].iter() {
                if c == ACUTE || c == GRAVE {
                    has_acute = true;
                }
            }
            if !has_acute {
                if let Some(pos) = self.positions(&span.replace(ACUTE, "").replace(GRAVE, "")) {
                    for p in pos {
                        if p <= (i - start) {
                            positions.push(start + p);
                        }
                    }
                }
            }
        }
        insert_marks_before(text, &positions, ACUTE)
    }
}

/// Вставити знак наголосу ПЕРЕД індексом `p` (конвенція `stress.trie`:
/// для «кава» значення `[2]` дає «ка́ва»).
fn insert_marks_before(text: &str, positions: &[usize], mark: char) -> String {
    if positions.is_empty() {
        return text.to_string();
    }
    let chars: Vec<char> = text.chars().collect();
    let mut sorted: Vec<usize> = positions.to_vec();
    sorted.sort_unstable();
    sorted.dedup();
    let mut out = String::with_capacity(text.len() + sorted.len() * mark.len_utf8());
    let mut prev = 0;
    for p in sorted {
        if p >= chars.len() {
            continue;
        }
        out.extend(&chars[prev..p]);
        out.push(mark);
        prev = p;
    }
    out.extend(&chars[prev..]);
    out
}

fn is_word_char(c: char) -> bool {
    c.is_alphabetic() && !c.is_numeric()
}

fn is_apost_or_hyphen(c: char) -> bool {
    matches!(c, '\'' | '’' | 'ʼ' | '`' | '-')
}

fn word_candidates(word: &str) -> Vec<String> {
    let mut out = Vec::new();
    out.push(word.to_string());
    out.push(word.to_lowercase());
    out.push(title_uk(word));
    out.push(capitalize_uk(word));
    let normalized: String = word
        .chars()
        .map(|c| if matches!(c, '’' | 'ʼ' | '`') { '\'' } else { c })
        .collect();
    if normalized != word {
        out.push(normalized.clone());
        out.push(normalized.to_lowercase());
        out.push(title_uk(&normalized));
        out.push(capitalize_uk(&normalized));
    }
    out
}

fn capitalize_uk(s: &str) -> String {
    let mut chars = s.chars();
    match chars.next() {
        Some(first) => first.to_uppercase().collect::<String>() + &chars.as_str().to_lowercase(),
        None => String::new(),
    }
}

fn title_uk(s: &str) -> String {
    let mut prev_is_letter = false;
    s.chars()
        .map(|c| {
            let out = if prev_is_letter {
                c.to_lowercase().next().unwrap_or(c)
            } else {
                c.to_uppercase().next().unwrap_or(c)
            };
            prev_is_letter = c.is_alphabetic();
            out
        })
        .collect()
}

fn parse_dictionary_value(value: &[u8]) -> Vec<(Vec<u8>, Vec<usize>)> {
    if !value.contains(&VALUE_SEP) {
        return vec![(Vec::new(), value.iter().map(|&b| b as usize).collect())];
    }
    value
        .split(|&b| b == VALUE_SEP)
        .filter(|item| !item.is_empty())
        .map(|item| match item.iter().position(|&b| b == POS_SEP) {
            Some(i) => (
                item[i + 1..].to_vec(),
                item[..i].iter().map(|&b| b as usize).collect(),
            ),
            None => (Vec::new(), item.iter().map(|&b| b as usize).collect()),
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_single_and_multi_records() {
        assert_eq!(parse_dictionary_value(&[2]), vec![(vec![], vec![2])]);
        let rec = [2, POS_SEP, 0x11, 0x6A, VALUE_SEP, 3, POS_SEP, 0x12, 0x6A];
        let entries = parse_dictionary_value(&rec);
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0].1, vec![2]);
        assert_eq!(entries[0].0, vec![0x11, 0x6A]);
        assert_eq!(entries[1].1, vec![3]);
    }
}
