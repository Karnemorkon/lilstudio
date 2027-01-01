//! Нормалізація тексту за еталоном `liltts.ukrainian.normalize`:
//! Unicode, лапки, апострофи, абревіатури, числа, дати, час, латиниця.
//!
//! Усі перетворення детерміновані та не потребують Python/num2words у рантаймі.

use std::collections::HashMap;
use std::sync::OnceLock;

use fancy_regex::Regex;
use unicode_normalization::UnicodeNormalization;

use crate::numbers::{cardinal, ordinal_in_case, Case, Gender};
use crate::stress_dict::{apply_manual_marks, StressUser, STRESS};

const ACUTE: char = '\u{0301}';

fn translate_quotes(c: char) -> Option<char> {
    match c {
        '‘' | '’' | '‚' | '‛' | '`' | 'ʼ' | 'ʹ' | '′' => Some('\''),
        '´' => Some(ACUTE),
        '“' | '”' | '„' | '‟' | '«' | '»' => Some('"'),
        '–' | '―' => Some('—'),
        '‑' => Some('-'),
        '[' | '{' => Some('('),
        ']' | '}' => Some(')'),
        'ы' => Some('и'),
        'Ы' => Some('И'),
        'э' => Some('е'),
        'Э' => Some('Е'),
        'ъ' | 'Ъ' => Some('\''),
        _ => None,
    }
}

pub const ABBREVIATIONS: &[(&str, &str)] = &[
    ("т. д.", "тощо"),
    ("т.д.", "тощо"),
    ("т. п.", "тощо"),
    ("т.п.", "тощо"),
    ("і т.д", "і так далі"),
    ("напр.", "наприклад"),
    ("див.", "дивись"),
    ("тис.", "тисяч"),
    ("млн", "мільйонів"),
    ("млрд", "мільярдів"),
    ("вул.", "вулиця"),
    ("просп.", "проспект"),
    ("грн.", "гривень"),
    ("коп.", "копійок"),
    ("ім.", "імені"),
    ("проф.", "професор"),
    ("акад.", "академік"),
    ("р.", "року"),
    ("рр.", "років"),
    ("ст.", "століття"),
    ("хв.", "хвилин"),
    ("сек.", "секунд"),
    ("год.", "годин"),
    ("кг", "кілограмів"),
    ("км", "кілометрів"),
];

const LATIN: &[(&str, &str)] = &[
    ("a", "а"), ("b", "б"), ("c", "к"), ("d", "д"), ("e", "е"), ("f", "ф"), ("g", "г"), ("h", "х"),
    ("i", "і"), ("j", "дж"), ("k", "к"), ("l", "л"), ("m", "м"), ("n", "н"), ("o", "о"), ("p", "п"),
    ("q", "к"), ("r", "р"), ("s", "с"), ("t", "т"), ("u", "у"), ("v", "в"), ("w", "в"), ("x", "кс"),
    ("y", "і"), ("z", "з"),
];
const LATIN_PAIRS: &[(&str, &str)] = &[
    ("sh", "ш"), ("ch", "ч"), ("th", "т"), ("ph", "ф"), ("oo", "у"), ("ee", "і"), ("kh", "х"),
    ("zh", "ж"), ("ck", "к"),
];
const LATIN_LETTER_NAMES: &[(&str, &str)] = &[
    ("a", "ей"), ("b", "бі"), ("c", "сі"), ("d", "ді"), ("e", "і"), ("f", "еф"), ("g", "джі"),
    ("h", "ейч"), ("i", "ай"), ("j", "джей"), ("k", "кей"), ("l", "ел"), ("m", "ем"), ("n", "ен"),
    ("o", "оу"), ("p", "пі"), ("q", "к'ю"), ("r", "ар"), ("s", "ес"), ("t", "ті"), ("u", "ю"),
    ("v", "ві"), ("w", "дабл ю"), ("x", "екс"), ("y", "вай"), ("z", "зед"),
];

const UNITS: &[(&str, Gender, [&str; 3])] = &[
    ("%", Gender::Masculine, ["відсоток", "відсотки", "відсотків"]),
    ("$", Gender::Masculine, ["долар", "долари", "доларів"]),
    ("€", Gender::Neuter, ["євро", "євро", "євро"]),
    ("₴", Gender::Feminine, ["гривня", "гривні", "гривень"]),
    ("грн", Gender::Feminine, ["гривня", "гривні", "гривень"]),
    ("°", Gender::Masculine, ["градус", "градуси", "градусів"]),
];

const ORDINAL_ENDINGS: &[(&str, Case, Gender)] = &[
    ("их", Case::Genitive, Gender::Plural),
    ("ого", Case::Genitive, Gender::Masculine),
    ("ыми", Case::Instrumental, Gender::Plural),
    ("ому", Case::Locative, Gender::Masculine),
    ("ій", Case::Nominative, Gender::Masculine),
    ("ий", Case::Nominative, Gender::Masculine),
    ("ої", Case::Genitive, Gender::Feminine),
    ("ими", Case::Instrumental, Gender::Plural),
    ("им", Case::Instrumental, Gender::Masculine),
    ("ім", Case::Locative, Gender::Masculine),
    ("ій", Case::Dative, Gender::Feminine),
    ("го", Case::Genitive, Gender::Masculine),
    ("му", Case::Locative, Gender::Masculine),
    ("а", Case::Nominative, Gender::Feminine),
    ("я", Case::Nominative, Gender::Feminine),
    ("е", Case::Nominative, Gender::Neuter),
    ("ї", Case::Genitive, Gender::Feminine),
    ("у", Case::Accusative, Gender::Feminine),
    ("ю", Case::Accusative, Gender::Feminine),
    ("і", Case::Nominative, Gender::Plural),
    ("х", Case::Genitive, Gender::Plural),
    ("й", Case::Nominative, Gender::Masculine),
];

fn is_word_char(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

fn is_word_boundary_before(chars: &[char], idx: usize) -> bool {
    idx == 0 || !(is_word_char(chars[idx - 1]) || chars[idx - 1] == '\'')
}

fn is_word_boundary_after(chars: &[char], end: usize) -> bool {
    end >= chars.len() || !is_word_char(chars[end])
}

fn replace_abbreviations(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let lower: String = text.to_lowercase();
    let lower_chars: Vec<char> = lower.chars().collect();
    let mut sorted: Vec<(&str, &str)> = ABBREVIATIONS.to_vec();
    sorted.sort_by_key(|(k, _)| std::cmp::Reverse(k.chars().count()));
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    while i < chars.len() {
        let mut matched = false;
        if is_word_boundary_before(&chars, i) {
            for (key, val) in &sorted {
                let klen = key.chars().count();
                if i + klen <= lower_chars.len()
                    && lower_chars[i..i + klen].iter().collect::<String>() == *key
                    && is_word_boundary_after(&chars, i + klen)
                {
                    out.push_str(val);
                    i += klen;
                    matched = true;
                    break;
                }
            }
        }
        if !matched {
            out.push(chars[i]);
            i += 1;
        }
    }
    out
}

fn plural_form(n: u64) -> usize {
    let last2 = (n % 100) as u32;
    if (11..=14).contains(&last2) {
        return 2;
    }
    match n % 10 {
        1 => 0,
        2 | 3 | 4 => 1,
        _ => 2,
    }
}

fn re(pattern: &str) -> Regex {
    Regex::new(pattern).unwrap_or_else(|e| panic!("invalid regex `{pattern}`: {e}"))
}

fn lookup_pair<'a>(table: &'a [(&'a str, &'a str)], key: &str) -> Option<&'a str> {
    table
        .iter()
        .find(|(k, _)| *k == key)
        .map(|(_, v)| *v)
}

fn replace_time(text: &str) -> String {
    let pattern = re(r"\b(\d{1,2}):(\d{2})\b");
    pattern
        .replace_all(text, |caps: &fancy_regex::Captures<'_, str>| {
            let hours: u64 = caps[1].parse().unwrap_or(0);
            let minutes: u64 = caps[2].parse().unwrap_or(0);
            let h = cardinal(hours, Gender::Feminine, Case::Nominative);
            let m = if minutes == 0 {
                "нуль нуль".to_string()
            } else {
                cardinal(minutes, Gender::Feminine, Case::Nominative)
            };
            format!(" {h} {m} ")
        })
        .into_owned()
}

fn replace_year(text: &str) -> String {
    let pattern = re(r"\b(\d{1,4})\s+(рік|року|році|роком|рр?\.)(?=\W|$)");
    pattern
        .replace_all(text, |caps: &fancy_regex::Captures<'_, str>| {
            let n: u64 = caps[1].parse().unwrap_or(0);
            let word = caps[2].to_lowercase();
            let case = match word.as_str() {
                "рік" => Case::Nominative,
                "року" | "р." | "рр." => Case::Genitive,
                "році" => Case::Locative,
                "роком" => Case::Instrumental,
                _ => Case::Genitive,
            };
            let shown = if word.ends_with('.') { "року" } else { word.as_str() };
            format!(" {} {shown}", ordinal_in_case(n, case, Gender::Masculine))
        })
        .into_owned()
}

fn replace_number(text: &str) -> String {
    let pattern = re(concat!(
        r"(?P<whole>\d{1,3}(?:[ \u{00a0}]\d{3})+|\d+)",
        r"(?:[.,](?P<fraction>\d+))?",
        r"(?:(?P<dash>-)(?P<ending>[а-яіїєґ]{1,3})\b)?",
        r"\s?(?P<unit>%|\$|€|₴|°|грн\b)?"
    ));
    pattern
        .replace_all(text, |caps: &fancy_regex::Captures<'_, str>| {
            let whole = caps.name("whole").map(|m| m.as_str()).unwrap_or("");
            let whole_clean: String = whole.chars().filter(|c| !c.is_whitespace()).collect();
            let n: u64 = whole_clean.parse().unwrap_or(0);
            if let (Some(dash), Some(ending)) = (
                caps.name("dash"),
                caps.name("ending"),
            ) {
                if !dash.as_str().is_empty() && !ending.as_str().is_empty() {
                    let key = ending.as_str().to_lowercase();
                    let (_, case, gender) = ORDINAL_ENDINGS
                        .iter()
                        .find(|(k, _, _)| *k == key)
                        .copied()
                        .unwrap_or(("", Case::Nominative, Gender::Masculine));
                    return format!(" {} ", ordinal_in_case(n, case, gender));
                }
            }
            if let Some(frac) = caps.name("fraction") {
                let f: u64 = frac.as_str().parse().unwrap_or(0);
                let mut s = format!(
                    " {} кома {} ",
                    cardinal(n, Gender::Feminine, Case::Nominative),
                    cardinal(f, Gender::Feminine, Case::Nominative)
                );
                if let Some(unit) = caps.name("unit") {
                    if let Some((_, forms)) = unit_by_name(unit.as_str()) {
                        s.push_str(forms[1]);
                    }
                }
                return s;
            }
            if let Some(unit) = caps.name("unit") {
                if let Some((gender, forms)) = unit_by_name(unit.as_str()) {
                    return format!(
                        " {} {} ",
                        cardinal(n, gender, Case::Nominative),
                        forms[plural_form(n)]
                    );
                }
            }
            let ending = caps.name("ending").map(|m| m.as_str()).unwrap_or("");
            format!(" {} ", cardinal(n, Gender::Masculine, Case::Nominative))
                + ending
        })
        .into_owned()
}

fn unit_by_name(unit: &str) -> Option<(Gender, [&'static str; 3])> {
    let key = unit.to_lowercase();
    UNITS.iter().find(|(k, _, _)| *k == key).map(|(_, g, f)| (*g, *f))
}

fn replace_latin(text: &str) -> String {
    let pattern = re("[A-Za-z]+");
    pattern
        .replace_all(text, |caps: &fancy_regex::Captures<'_, str>| {
            let word = caps.get(0).unwrap().as_str();
            if word.chars().all(|c| c.is_ascii_uppercase()) && word.len() <= 5 {
                return word
                    .chars()
                    .map(|c| {
                        lookup_pair(LATIN_LETTER_NAMES, &c.to_ascii_lowercase().to_string())
                            .unwrap_or("")
                    })
                    .collect::<Vec<_>>()
                    .join(" ");
            }
            let lower = word.to_ascii_lowercase();
            let bytes = lower.as_bytes();
            let mut out = String::new();
            let mut i = 0;
            while i < bytes.len() {
                let pair = if i + 1 < bytes.len() {
                    &lower[i..i + 2]
                } else {
                    ""
                };
                if let Some(v) = lookup_pair(LATIN_PAIRS, pair) {
                    out.push_str(v);
                    i += 2;
                } else {
                    let ch = lower[i..].chars().next().unwrap();
                    out.push_str(lookup_pair(LATIN, &ch.to_string()).unwrap_or(""));
                    i += ch.len_utf8();
                }
            }
            out
        })
        .into_owned()
}

const IOTATED: &[char] = &['я', 'ю', 'є', 'ї'];
const CONSONANT_LETTERS: &[char] = &[
    'б', 'в', 'г', 'ґ', 'д', 'ж', 'з', 'к', 'л', 'м', 'н', 'п', 'р', 'с', 'т', 'ф', 'х', 'ц', 'ч', 'ш', 'щ',
];

/// Словник для відновлення апострофів (`stress.trie` / список_wordforms).
/// Містить lowercase слова з апострофами.
pub type Lexicon = std::collections::HashSet<String>;

fn restore_word(word: &str, lexicon: &Lexicon) -> String {
    let lower: String = word
        .to_lowercase()
        .chars()
        .filter(|&c| c != STRESS)
        .collect();
    if lexicon.is_empty() || lower.contains('\'') || lexicon.contains(&lower) {
        return word.to_string();
    }
    let chars: Vec<char> = lower.chars().collect();
    let mut found = Vec::new();
    for i in 1..chars.len() {
        if IOTATED.contains(&chars[i]) && CONSONANT_LETTERS.contains(&chars[i - 1]) {
            let mut candidate = String::new();
            candidate.extend(&chars[..i]);
            candidate.push('\'');
            candidate.extend(&chars[i..]);
            if lexicon.contains(&candidate) {
                found.push(i);
            }
        }
    }
    if found.len() != 1 {
        return word.to_string();
    }
    // Позиція апострофа в оригінальному слові (без урахування STRESS).
    let letters: Vec<usize> = word
        .char_indices()
        .filter(|(_, c)| *c != STRESS)
        .map(|(i, _)| i)
        .collect();
    let pos = letters[found[0]];
    let mut out = String::with_capacity(word.len() + 1);
    out.push_str(&word[..pos]);
    out.push('\'');
    out.push_str(&word[pos..]);
    out
}

fn restore_apostrophes(text: &str, lexicon: &Lexicon) -> String {
    let word_re = re(r"[А-Яа-яІіЇїЄєҐґˈ]+(?:'[А-Яа-яІіЇїЄєҐґˈ]+)*");
    word_re
        .replace_all(text, |caps: &fancy_regex::Captures<'_, str>| {
            restore_word(caps.get(0).unwrap().as_str(), lexicon)
        })
        .into_owned()
}

static EMPTY_LEXICON: OnceLock<Lexicon> = OnceLock::new();

/// Повна нормалізація тексту за контрактом `liltts.ukrainian.normalize`.
///
/// Якщо передано `stress_user`, ручні наголоси (`+`, `´`, `U+0301`, `ˈ`)
/// застосовуються **до** нормалізації (інакше `+` буде замінено на «плюс»).
pub fn normalize_with(text: &str, stress_user: Option<&StressUser>, lexicon: Option<&Lexicon>) -> String {
    let text = match stress_user {
        Some(dict) => apply_manual_marks(text, dict).0,
        None => text.to_string(),
    };
    let text: String = text.nfd().collect();
    let text: String = text
        .chars()
        .map(|c| translate_quotes(c).unwrap_or(c))
        .collect();
    let text = text.replace(ACUTE, &STRESS.to_string());
    let text: String = text.nfc().collect();
    let text = re(r"[\u{0300}-\u{036f}]").replace_all(&text, "").into_owned();
    let text = re(r"\.{3,}").replace_all(&text, "…").into_owned();
    let text = re(r"-{2,}|\s-\s|^-\s").replace_all(&text, "—").into_owned();
    let text = text
        .replace('№', " номер ")
        .replace('§', " параграф ")
        .replace('&', " і ")
        .replace('+', " плюс ");
    let text = replace_abbreviations(&text);
    let text = replace_time(&text);
    let text = replace_year(&text);
    let text = replace_number(&text);
    let text = replace_latin(&text);
    let text = restore_apostrophes(
        &text,
        lexicon.unwrap_or_else(|| EMPTY_LEXICON.get_or_init(Lexicon::new)),
    );
    let text = re(r"\s+([,.?!;:…)])").replace_all(&text, "$1").into_owned();
    re(r"\s+").replace_all(&text, " ").trim().to_string()
}

pub fn normalize(text: &str) -> String {
    normalize_with(text, None, None)
}

pub fn normalize_abbreviations_map() -> HashMap<String, String> {
    ABBREVIATIONS
        .iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_punctuation_and_quotes() {
        assert_eq!(normalize("«Привіт…»  —   світ!"), "\"Привіт…\" — світ!");
    }

    #[test]
    fn normalizes_numbers_and_time() {
        let s = normalize("О 9:30 було 2026 рік, 5 кг і 21 гривня.");
        assert!(s.contains("дев'ять тридцять"), "{s}");
        assert!(s.contains("дві тисячі двадцять шостий"), "{s}");
        assert!(s.contains("двадцять один гривня"), "{s}");
        assert!(s.contains("п'ять кілограмів"), "{s}");
    }

    #[test]
    fn stress_marks_survive_normalization() {
        // Як і в еталонному liltts.ukrainian.normalize, `+` без попереднього
        // переведення ручних наголосів читається як «плюс».
        assert_eq!(normalize("ка+ва"), "ка плюс ва");
        assert_eq!(normalize("ка́ва"), "каˈва");
        assert_eq!(normalize("ка´ва"), "каˈва");
        assert_eq!(normalize_with("ка+ва", Some(&StressUser::default()), None), "каˈва");
    }

    #[test]
    fn latin_transliteration() {
        assert_eq!(normalize("Hello"), "хелло");
        assert_eq!(normalize("CPU"), "сі пі ю");
    }
}
