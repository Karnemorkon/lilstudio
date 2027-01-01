//! Порт `lilstressor/vocab.py` (Apache-2.0): детермінований токенізатор,
//! UTF-8 символний словник, FNV-1a хешування слів та 3..5-грам.

pub const ACUTE: char = '\u{0301}';
pub const GRAVE: char = '\u{0300}';

pub const UK_LOWER: &str = "абвгґдеєжзиіїйклмнопрстуфхцчшщьюя";
pub const UK_UPPER: &str = "АБВГҐДЕЄЖЗИІЇЙКЛМНОПРСТУФХЦЧШЩЬЮЯ";
pub const VOWELS: &str = "аеєиіїоуюяАЕЄИІЇОУЮЯ";
pub const APOS_CHARS: &str = "'’ʼ`´‘ʹ′";

pub const EXTRA_CHARS: &str = concat!(
    " 0123456789",
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ",
    ".,!?;:—–-()«»\"'№%+/\\@#$&*=[]{}<>~^_|…"
);

pub const PAD_ID: i64 = 0;
pub const BOS_ID: i64 = 1;
pub const EOS_ID: i64 = 2;
pub const UNK_ID: i64 = 3;
pub const BYTE_OFFSET: i64 = 4;
pub const CHAR_OFFSET: i64 = 260;
pub const MAX_WORD_CHARS: usize = 32;
pub const MAX_NGRAMS_PER_WORD: usize = 48;

pub fn char_to_id() -> std::collections::HashMap<char, i64> {
    let mut map = std::collections::HashMap::new();
    let mut idx = CHAR_OFFSET;
    for ch in UK_LOWER.chars().chain(UK_UPPER.chars()).chain(EXTRA_CHARS.chars()) {
        map.entry(ch).or_insert_with(|| {
            let id = idx;
            idx += 1;
            id
        });
    }
    map
}

pub fn is_uk_letter(c: char) -> bool {
    UK_LOWER.contains(c) || UK_UPPER.contains(c)
}

pub fn is_vowel(c: char) -> bool {
    VOWELS.contains(c)
}

pub fn is_apos(c: char) -> bool {
    APOS_CHARS.contains(c)
}

pub fn fnv1a_32(s: &str) -> u32 {
    let mut h = 0x811C_9DC5u32;
    for b in s.as_bytes() {
        h ^= *b as u32;
        h = h.wrapping_mul(0x0100_0193);
    }
    h
}

pub fn canonical_lower(surface: &str) -> String {
    surface
        .chars()
        .map(|c| if is_apos(c) { '\'' } else { c.to_lowercase().next().unwrap_or(c) })
        .collect()
}

pub fn encode_char(ch: char, map: &std::collections::HashMap<char, i64>) -> i64 {
    let ch = if is_apos(ch) { '\'' } else { ch };
    if let Some(&cid) = map.get(&ch) {
        return cid;
    }
    let mut buf = [0u8; 4];
    BYTE_OFFSET + ch.encode_utf8(&mut buf).as_bytes()[0] as i64
}

pub fn hash_word_id(surface: &str, buckets: i64) -> i64 {
    let norm = canonical_lower(surface);
    if norm.is_empty() {
        return 0;
    }
    1 + (fnv1a_32(&format!("<{norm}>")) as i64 % (buckets - 1))
}

pub fn hash_ngram_ids(
    surface: &str,
    buckets: i64,
    min_n: usize,
    max_n: usize,
    max_ngrams: usize,
) -> Vec<i64> {
    let norm: Vec<char> = format!("<{}>", canonical_lower(surface)).chars().collect();
    let mut ids = Vec::with_capacity(max_ngrams.min(48));
    for n in min_n..=max_n {
        if norm.len() < n {
            continue;
        }
        for w in norm.windows(n) {
            let s: String = w.iter().collect();
            ids.push(1 + (fnv1a_32(&s) as i64 % (buckets - 1)));
            if ids.len() >= max_ngrams {
                return ids;
            }
        }
    }
    if ids.is_empty() {
        ids.push(1 + (fnv1a_32(&norm.iter().collect::<String>()) as i64 % (buckets - 1)));
    }
    ids
}

#[derive(Debug, Clone)]
pub struct TokenSpan {
    /// Байтовий зсув початку в оригінальному тексті (Python str-індекс == Rust char-індекс).
    pub start: usize,
    pub end: usize,
    pub surface: String,
    pub is_uk_word: bool,
    pub vowel_indices: Vec<usize>,
    pub hyphen_adjacent: bool,
}

/// Детермінований сканер, ідентичний `lilstressor.vocab.tokenize_text`.
/// `start`/`end` — індекси символів (Unicode scalar), як у Python `str`.
pub fn tokenize_text(text: &str) -> Vec<TokenSpan> {
    let chars: Vec<char> = text.chars().collect();
    let n = chars.len();
    let mut tokens = Vec::new();
    let mut i = 0;
    while i < n {
        let ch = chars[i];
        if ch.is_whitespace() {
            i += 1;
            continue;
        }
        if is_uk_letter(ch) {
            let start = i;
            i += 1;
            while i < n {
                let c = chars[i];
                if is_uk_letter(c) {
                    i += 1;
                } else if is_apos(c) && i + 1 < n && is_uk_letter(chars[i + 1]) {
                    i += 2;
                } else {
                    break;
                }
            }
            let surface: String = chars[start..i].iter().collect();
            let vowel_indices = chars[start..i]
                .iter()
                .enumerate()
                .filter(|(_, c)| is_vowel(**c))
                .map(|(j, _)| j)
                .collect();
            tokens.push(TokenSpan {
                start,
                end: i,
                surface,
                is_uk_word: true,
                vowel_indices,
                hyphen_adjacent: false,
            });
        } else {
            let start = i;
            if ch.is_alphanumeric() {
                i += 1;
                while i < n && chars[i].is_alphanumeric() && !is_uk_letter(chars[i]) {
                    i += 1;
                }
            } else {
                i += 1;
            }
            let surface: String = chars[start..i].iter().collect();
            tokens.push(TokenSpan {
                start,
                end: i,
                surface,
                is_uk_word: false,
                vowel_indices: Vec::new(),
                hyphen_adjacent: false,
            });
        }
    }
    for idx in 0..tokens.len() {
        if !tokens[idx].is_uk_word {
            continue;
        }
        let left_hy = idx > 0 && tokens[idx - 1].surface == "-" && tokens[idx - 1].end == tokens[idx].start;
        let right_hy = idx + 1 < tokens.len()
            && tokens[idx + 1].surface == "-"
            && tokens[idx].end == tokens[idx + 1].start;
        if left_hy || right_hy {
            tokens[idx].hyphen_adjacent = true;
        }
    }
    tokens
}

pub fn strip_stress_marks(text: &str) -> String {
    text.replace(ACUTE, "").replace(GRAVE, "")
}

pub fn insert_stress_marks(text: &str, positions: &[usize], mark: char) -> String {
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
        // mark після голосної (конвенція liltts: каˈва)
        out.extend(&chars[prev..=p]);
        out.push(mark);
        prev = p + 1;
    }
    out.extend(&chars[prev..]);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fnv1a_matches_reference() {
        assert_eq!(fnv1a_32("привіт"), 839_842_187);
        assert_eq!(fnv1a_32("<кава>"), 234_742_711);
        assert_eq!(hash_word_id("привіт", 65536), 22958);
        assert_eq!(
            hash_ngram_ids("кава", 65536, 3, 5, 48),
            vec![59537, 8578, 538, 42656, 60308, 15106, 3887, 2990, 4464]
        );
    }

    #[test]
    fn tokenizer_handles_apostrophes_and_hyphens() {
        let toks = tokenize_text("з'являється все-таки 2026!");
        assert_eq!(toks[0].surface, "з'являється");
        assert!(toks[0].is_uk_word);
        assert!(toks[0].hyphen_adjacent == false);
        assert!(toks.iter().any(|t| t.surface == "все" && t.hyphen_adjacent));
        assert!(toks.iter().any(|t| t.surface == "2026" && !t.is_uk_word));
    }

    #[test]
    fn inserts_marks_after_vowels() {
        assert_eq!(
            insert_stress_marks("кава", &[1], '\u{0301}'),
            "ка́ва"
        );
    }
}
