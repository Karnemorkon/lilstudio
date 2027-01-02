//! Графемо-фонемний переклад та токенізація за еталоном `liltts.ukrainian` / `liltts.text`.
//!
//! Порядок символів заморожено вагами (`model.json::symbols`, 116 записів).
//! Портовано з `liltts` (Apache-2.0): Wiktionary uk-pron, асиміляція,
//! гемінати, алофони /ʋ/; редукція голосних НЕ застосовується (її несе `stress`).

use std::collections::HashMap;

use anyhow::{bail, Result};
use fancy_regex::Regex;

use crate::stress_dict::STRESS;

pub const PAD: &str = "<pad>";
pub const START: &str = "<bos>";
pub const END: &str = "<eos>";
pub const GAP: &str = "<sp>";
pub const UNKNOWN: &str = "<unk>";

pub const PUNCTUATION: &[&str] = &[
    ",", ".", "?", "!", ";", ":", "\"", "'", "(", ")", "—", "…",
];

/// 18 голосних/приголосних нумерація збігається з `model.json::symbols`.
pub const CONSONANTS: &[&str] = &[
    "p", "pʲ", "pː", "pʲː",
    "b", "bʲ", "bː", "bʲː",
    "t", "tʲ", "tː", "tʲː",
    "d", "dʲ", "dː", "dʲː",
    "k", "kʲ", "kː", "kʲː",
    "ɡ", "ɡʲ", "ɡː", "ɡʲː",
    "f", "fʲ", "fː", "fʲː",
    "s", "sʲ", "sː", "sʲː",
    "z", "zʲ", "zː", "zʲː",
    "ʃ", "ʃʲ", "ʃː", "ʃʲː",
    "ʒ", "ʒʲ", "ʒː", "ʒʲː",
    "x", "xʲ", "xː", "xʲː",
    "ɦ", "ɦʲ", "ɦː", "ɦʲː",
    "m", "mʲ", "mː", "mʲː",
    "n", "nʲ", "nː", "nʲː",
    "l", "lʲ", "lː", "lʲː",
    "r", "rʲ", "rː", "rʲː",
    "ʋ", "ʋʲ", "ʋː", "ʋʲː",
    "t͡s", "t͡sʲ", "t͡sː", "t͡sʲː",
    "d͡z", "d͡zʲ", "d͡zː", "d͡zʲː",
    "t͡ʃ", "t͡ʃʲ", "t͡ʃː", "t͡ʃʲː",
    "d͡ʒ", "d͡ʒʲ", "d͡ʒː", "d͡ʒʲː",
    "j", "jː", "w", "ʍ", "u̯",
];

pub const VOWELS: &[&str] = &["ɑ", "ɛ", "i", "ɪ", "u", "ɔ"];

pub const SPECIALS: &[&str] = &[PAD, START, END, GAP, UNKNOWN];

/// Повний інвентар 116 символів у фіксованому порядку.
pub fn symbols() -> Vec<&'static str> {
    let mut out = Vec::with_capacity(116);
    out.extend_from_slice(SPECIALS);
    out.extend_from_slice(PUNCTUATION);
    out.extend_from_slice(CONSONANTS);
    out.extend_from_slice(VOWELS);
    out
}

pub fn symbol_id_map() -> HashMap<&'static str, usize> {
    symbols()
        .into_iter()
        .enumerate()
        .map(|(i, s)| (s, i))
        .collect()
}

fn is_sounding(sym: &str) -> bool {
    CONSONANTS.contains(&sym) || VOWELS.contains(&sym)
}

pub const CLITICS: &[&str] = &[
    "а", "б", "би", "в", "во", "ж", "же", "з", "зі", "зо", "й", "і", "із", "к", "ку", "на", "над", "не",
    "о", "об", "од", "по", "під", "при", "про", "та", "у", "за", "до", "від", "без", "для", "чи", "ще",
    "аж", "хоч", "ось", "от",
];

pub const VOWEL_LETTERS: &[char] = &['а', 'е', 'є', 'и', 'і', 'ї', 'о', 'у', 'ю', 'я'];
pub const LETTERS: &[char] = &[
    'а', 'б', 'в', 'г', 'ґ', 'д', 'е', 'є', 'ж', 'з', 'и', 'і', 'ї', 'й', 'к', 'л', 'м', 'н', 'о', 'п',
    'р', 'с', 'т', 'у', 'ф', 'х', 'ц', 'ч', 'ш', 'щ', 'ь', 'ю', 'я', '\'',
];

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Phonemes {
    pub symbols: Vec<String>,
    pub ids: Vec<i64>,
    pub stress: Vec<i64>,
    pub unknown: Vec<String>,
    /// Для кожного маркера `\u{e000}` у вихідному тексті — індекс першого символу слова після нього.
    pub marks: Vec<usize>,
}

impl Phonemes {
    pub fn append(&mut self, ids: &HashMap<&'static str, usize>, symbol: &str, level: i64) {
        let id = ids.get(symbol).copied().unwrap_or(4); // <unk>
        self.symbols.push(symbol.to_string());
        self.ids.push(id as i64);
        self.stress.push(level);
    }
}

fn re(pattern: &str) -> Regex {
    Regex::new(pattern).unwrap_or_else(|e| panic!("invalid regex `{pattern}`: {e}"))
}

const ORTHOGRAPHIC: &[(&str, &str)] = &[
    ("нтськ", "ньськ"),
    ("стськ", "ськ"),
    ("нтст", "нст"),
    ("стч", "шч"),
    ("стд", "зд"),
    ("стс", "сː"),
    ("^зш", "шː"),
    ("зш", "жш"),
    ("^зч", "шч"),
    ("зч", "жч"),
    (r"([бвгґд])\1", "${1}ː"),
    (r"([^д]+)жж", "${1}жː"),
    (r"([^д]+)зз", "${1}зː"),
    (r"([йклмнпрстфхцчшщ])\1", "${1}ː"),
    ("дждж", "джː"),
    ("дздз", "дзː"),
];

const CHARS_3: &[(&str, &str)] = &[("дзь", "d͡zʲ"), ("тьс", "t͡sʲː")];

const CHARS_2: &[(&str, &str)] = &[
    ("дж", "d͡ʒ"),
    ("дз", "d͡z"),
    ("дс", "d͡zs"),
    ("дш", "d͡ʒʃ"),
    ("дч", "d͡ʒt͡ʃ"),
    ("дц", "d͡zt͡s"),
    ("тс", "t͡s"),
    ("тш", "t͡ʃʃ"),
    ("тч", "t͡ʃː"),
    ("тц", "t͡sː"),
];

const CHARS_1: &[(&str, &str)] = &[
    ("а", "ɑ"), ("б", "b"), ("в", "ʋ"), ("г", "ɦ"), ("ґ", "ɡ"), ("д", "d"), ("е", "ɛ"), ("є", "jɛ"),
    ("ж", "ʒ"), ("з", "z"), ("и", "ɪ"), ("і", "i"), ("ї", "ji"), ("й", "j"), ("к", "k"), ("л", "l"),
    ("м", "m"), ("н", "n"), ("о", "ɔ"), ("п", "p"), ("р", "r"), ("с", "s"), ("т", "t"), ("у", "u"),
    ("ф", "f"), ("х", "x"), ("ц", "t͡s"), ("ч", "t͡ʃ"), ("ш", "ʃ"), ("щ", "ʃt͡ʃ"), ("ь", "ʲ"),
    ("ю", "ju"), ("я", "jɑ"), ("ˈ", "ˈ"),
];

const PALATALIZABLE: &str = r"[tdsznlrbpʋfɡmkɦxʃʒ]";
const VOICED_OBSTRUENT: &str = r"[bdzʒɡɦ]";
const VOWEL: &str = r"[ɑɛiɪuɔ]";
const VOICING: &[(&str, &str)] = &[
    ("p", "b"), ("s", "z"), ("t͡sʲ", "d͡zʲ"), ("t", "d"), ("f", "v"), ("ʃt͡ʃ", "ʒd͡ʒ"),
    ("x", "ɦ"), ("k", "ɡ"), ("ʃ", "ʒ"), ("tʲ", "dʲ"), ("sʲ", "zʲ"), ("t͡ʃ", "d͡ʒ"), ("t͡s", "d͡z"),
];

/// IPA одного слова (нижній регістр, `ˈ` після наголошеної голосної, `'` — апостроф).
pub fn word_ipa(word: &str) -> String {
    let mut p = word.to_string();
    for (pat, rep) in ORTHOGRAPHIC {
        p = re(pat).replace_all(&p, *rep).into_owned();
    }
p = p.replace('\'', "!");
    for table in [CHARS_3, CHARS_2, CHARS_1] {
        for (k, v) in table {
            p = p.replace(k, v);
        }
    }
    // Порядок заміни однолітерних таблиць має значення: спершу дві/трилітерні,
    // потім однолітерні, і лише після цього — довгі ключі типу "ь" -> "ʲ" (не конфліктують).
p = re(&format!("({VOWEL})ˈ")).replace_all(&p, "ˈ$1").into_owned();
    p = re("ˈ+").replace_all(&p, "ˈ").into_owned();

    // палаталізація перед /i/ та /j/
    p = re(&format!("({PALATALIZABLE})(ː?)(ˈ?)i"))
        .replace_all(&p, "${1}ʲ$2${3}i")
        .into_owned();
    p = re(&format!("({PALATALIZABLE})(ː?)j"))
        .replace_all(&p, "${1}ʲ$2")
        .into_owned();
    p = p.replace("ʲːj", "ʲː");
p = re("st͡sʲː?").replace_all(&p, "sʲt͡sʲ").into_owned();

    // регресивна асиміляція дзвінкості
    loop {
        let prev = p.clone();
        for (voiceless, voiced) in VOICING {
            let pat = format!("{voiceless}({VOICED_OBSTRUENT}+)");
            p = re(&pat).replace_all(&p, format!("{voiced}$1")).into_owned();
        }
        if p == prev {
            break;
        }
    }
p = p.replace('v', "ʋ");

    // м'які зубні перед м'якими приголосними
    let non_soft = r"[^ʲ\W\d_ˈ͡ː!]";
    p = re(&format!("([tdsznl])({non_soft})ʲ"))
        .replace_all(&p, "${1}ʲ${2}ʲ")
        .into_owned();
    p = re(r"([tdsznl])t͡sʲ").replace_all(&p, "${1}ʲt͡sʲ").into_owned();
    p = re(r"([tdsznl])d͡zʲ").replace_all(&p, "${1}ʲd͡zʲ").into_owned();
    p = re(&format!("t͡s({non_soft})ʲ"))
        .replace_all(&p, "t͡sʲ${1}ʲ")
        .into_owned();
    p = re(&format!("d͡z({non_soft})ʲ"))
        .replace_all(&p, "d͡zʲ${1}ʲ")
        .into_owned();
    p = p.replace("d͡zt͡sʲ", "d͡zʲt͡sʲ").replace("t͡sd͡zʲ", "t͡sʲd͡zʲ");

    // шиплячі перед сичими, сичі перед шиплячими
    for (from, to) in [
        ("ʒt͡sʲ", "zʲt͡sʲ"),
        ("t͡ʃt͡sʲ", "t͡sʲː"),
        ("ʃt͡sʲ", "sʲt͡sʲ"),
        ("ʃsʲ", "sʲː"),
        ("zʒ", "ʒː"),
        ("sʃ", "ʃː"),
        ("zt͡s", "ʒt͡s"),
        ("zd͡ʒ", "ʒd͡ʒ"),
    ] {
        p = p.replace(from, to);
    }
    p = re("ʲʲ+").replace_all(&p, "ʲ").into_owned();

    // алофони /ʋ/
p = re(&format!("({VOWEL})ʋ(?=[bdzʒɡɦmnlrpftskxʃʋjt]|$|!)"))
        .replace_all(&p, "${1}u̯")
        .into_owned();
    p = re(r"(^|[^ɑɛiɪuɔ̯])ʋ(ˈ?[ɔu])")
        .replace_all(&p, "${1}w$2")
        .into_owned();
p = re("^ʋ(?=[ptkfsʃx])").replace_all(&p, "ʍ").into_owned();
    p = p.replace('!', "");
    p = re("ʲ?ːʲ").replace_all(&p, "ʲː").into_owned();
    p
}

fn normalize_unit_phone(unit: &str) -> String {
    let base: String = unit
        .chars()
        .filter(|c| !matches!(c, 'ʲ' | 'ː' | '̯'))
        .collect();
    let mut out = base;
    if unit.contains('ʲ') {
        out.push('ʲ');
    }
    if unit.contains('ː') {
        out.push('ː');
    }
    if unit.contains('̯') {
        out.push('̯');
    }
    out
}

fn inventory_sound(sound: &str, ids: &HashMap<&'static str, usize>) -> Option<&'static str> {
    if ids.contains_key(sound) {
        // Статичні рядки з таблиць мають 'static час життя.
        return CONSONANTS
            .iter()
            .chain(VOWELS.iter())
            .copied()
            .find(|&s| s == sound);
    }
    for candidate in [
        sound.replace('ː', ""),
        sound.replace('ʲ', ""),
        sound.replace('ː', "").replace('ʲ', ""),
        sound.replace('̯', ""),
    ] {
        if ids.contains_key(candidate.as_str()) {
            return CONSONANTS
                .iter()
                .chain(VOWELS.iter())
                .copied()
                .find(|&s| s == candidate);
        }
    }
    None
}

/// `[(phone, stress), ...]` для одного слова.
pub fn word_phones(word: &str) -> Vec<(String, i64)> {
    let ipa = word_ipa(word);
    let unit_re = re(r"ˈ|(?:[td]͡[szʃʒ]|[a-zɑɛɪɔʊɐʋɦɡʃʒʍ])[ʲː̯]*");
    let mut phones: Vec<(String, i64)> = Vec::new();
    let mut stressed = false;
    for m in unit_re.find_iter(&ipa) {
        let unit = m.expect("unit regex").as_str();
        if unit == "ˈ" {
            stressed = true;
            continue;
        }
        let unit = normalize_unit_phone(unit);
        let level = if VOWELS.contains(&unit.as_str()) && stressed {
            stressed = false;
            1
        } else {
            0
        };
        phones.push((unit, level));
    }
    let vowel_count = phones
        .iter()
        .filter(|(p, _)| VOWELS.contains(&p.as_str()))
        .count();
    let any_stress = phones.iter().any(|(_, s)| *s != 0);
    let plain = word.replace(STRESS, "");
    if vowel_count == 1 && !any_stress && !CLITICS.contains(&plain.as_str()) {
        if let Some(i) = phones
            .iter()
            .position(|(p, _)| VOWELS.contains(&p.as_str()))
        {
            phones[i].1 = 1;
        }
    }
    phones
}

/// Слова шматка тексту (без пунктуації) як списки `(phone, stress)`.
pub fn phrase_words(piece: &str) -> Vec<Vec<(String, i64)>> {
    let mut words = Vec::new();
    for raw in piece.split(|c: char| c.is_whitespace() || c == '-') {
        let word: String = raw
            .to_lowercase()
            .chars()
            .filter(|&c| LETTERS.contains(&c) || c == STRESS)
            .collect();
        let word = word.trim_matches('\'');
        if word.replace(STRESS, "").trim_matches('\'').is_empty() {
            continue;
        }
        // один наголос на слово: зайві (помилка корпусу) викидаємо
        let word = if word.matches(STRESS).count() > 1 {
            let first = word.find(STRESS).unwrap();
            let mut out = String::new();
            out.push_str(&word[..first + STRESS.len_utf8()]);
            out.push_str(&word[first + STRESS.len_utf8()..].replace(STRESS, ""));
            out
        } else {
            word.to_string()
        };
        let letters: String = word.replace(STRESS, "").replace('\'', "");
        // Кількість символів, а не байтів: «й» (2 байти UTF-8) — повноцінне слово, не абревіатура.
        if !word.chars().any(|c| VOWEL_LETTERS.contains(&c)) && letters.chars().count() > 1 {
            // Абревіатури типу ДТП, США: вимовляємо по літерах.
            for c in word.chars() {
                if let Some((_, name)) = CYRILLIC_LETTER_NAMES.iter().find(|(k, _)| *k == c.to_string()) {
                    words.push(word_phones(name));
                }
            }
            continue;
        }
        let phones = word_phones(&word);
        if !phones.is_empty() {
            words.push(phones);
        }
    }
    words
}

pub const CYRILLIC_LETTER_NAMES: &[(&str, &str)] = &[
    ("б", "бе"), ("в", "ве"), ("г", "ге"), ("ґ", "ґе"), ("д", "де"), ("ж", "же"), ("з", "зе"),
    ("к", "ка"), ("л", "ел"), ("м", "ем"), ("н", "ен"), ("п", "пе"), ("р", "ер"), ("с", "ес"),
    ("т", "те"), ("ф", "еф"), ("х", "ха"), ("ц", "це"), ("ч", "че"), ("ш", "ша"), ("щ", "ща"),
];

/// Розбити текст на пунктуаційні знаки та шматки між ними (з урахуванням апострофа всередині слова).
pub fn pieces(text: &str) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    let mut out = Vec::new();
    let mut start = 0usize;
    let is_punct = |c: char| PUNCTUATION.contains(&c.to_string().as_str());
    for (i, &ch) in chars.iter().enumerate() {
        if !is_punct(ch) {
            continue;
        }
        if ch == '\'' && i > 0 && i + 1 < chars.len() {
            let before = chars[i - 1];
            let after = chars[i + 1];
            if (before.is_alphabetic() && (after.is_alphabetic() || after == STRESS))
                || (before == STRESS && after.is_alphabetic())
            {
                continue;
            }
        }
        let word: String = chars[start..i].iter().collect();
        let word = word.trim();
        if !word.is_empty() {
            out.push(word.to_string());
        }
        out.push(ch.to_string());
        start = i + 1;
    }
    let tail: String = chars[start..].iter().collect();
    let tail = tail.trim();
    if !tail.is_empty() {
        out.push(tail.to_string());
    }
    out
}

/// Кількість слів із звучанням у нормалізованому тексті (для `\ue000` маркерів).
pub fn words_in(text: &str) -> usize {
    pieces(text)
        .iter()
        .filter(|p| !PUNCTUATION.contains(&p.as_str()))
        .map(|p| phrase_words(p).len())
        .sum()
}

/// Фонемізація тексту за еталонним контрактом `liltts.text.phonemize`.
///
/// `auto_stress` — зовнішній резолвер наголосу для слів без явної мітки
/// (наприклад, `lilstressor-uk` + `stress.trie`). Якщо повертає `None`,
/// застосовується правило односкладових не-клітик.
pub fn phonemize<F>(text: &str, auto_stress: Option<&F>) -> Result<Phonemes>
where
    F: Fn(&str) -> Option<String>,
{
    if text.trim().is_empty() {
        bail!("the text must be a non-empty string");
    }
    let mark = '\u{e000}';
    let parts: Vec<&str> = text.split(mark).collect();
    let mut before = Vec::with_capacity(parts.len().saturating_sub(1));
    let mut acc = String::new();
    for (k, head) in parts.iter().enumerate() {
        if k + 1 < parts.len() {
            let joined: String = parts[..=k].concat();
            before.push(if joined.trim().is_empty() {
                0
            } else {
                words_in(&crate::normalize::normalize(&joined))
            });
        }
        acc.push_str(head);
    }
    let normalized = crate::normalize::normalize(&acc);
    let stressed_text = match auto_stress {
        Some(resolver) => crate::stress_dict::apply_auto_stress(&normalized, resolver),
        None => normalized,
    };

    let ids = symbol_id_map();
    let mut result = Phonemes::default();
    result.append(&ids, START, 0);
    let mut said = 0usize;
    for piece in pieces(&stressed_text) {
        if PUNCTUATION.contains(&piece.as_str()) {
            if result.symbols.last().map(|s| s.as_str()) != Some(piece.as_str()) {
                result.append(&ids, &piece, 0);
            }
            continue;
        }
        for word in phrase_words(&piece) {
            while before.first().is_some_and(|&b| b <= said) {
                result.marks.push(result.ids.len());
                before.remove(0);
            }
            said += 1;
            if result
                .ids
                .last()
                .is_some_and(|&id| is_sounding(symbols().get(id as usize).copied().unwrap_or("")))
            {
                result.append(&ids, GAP, 0);
            }
            for (sound, level) in word {
                if let Some(symbol) = inventory_sound(&sound, &ids) {
                    let lvl = if VOWELS.contains(&symbol) { level } else { 0 };
                    result.append(&ids, symbol, lvl);
                } else {
                    result.unknown.push(sound);
                    result.append(&ids, UNKNOWN, 0);
                }
            }
        }
    }
    result.marks.extend(std::iter::repeat(result.ids.len()).take(before.len()));
    result.append(&ids, END, 0);
    let has_sounding = result
        .ids
        .iter()
        .any(|&id| is_sounding(symbols().get(id as usize).copied().unwrap_or("")));
    if !has_sounding {
        bail!("UnreadableText: there is nothing to pronounce in this text");
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn symbol_inventory_matches_model_json() {
        let meta = lilstudio_infer::LilttsMeta::from_file(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../lilstudio-infer/tests/fixtures/model.json"
        ))
        .unwrap();
        assert_eq!(symbols(), meta.symbols);
        assert_eq!(symbols().len(), 116);
    }

    #[test]
    fn basic_ipa() {
        assert_eq!(word_ipa("кава"), "kɑʋɑ");
        assert_eq!(word_ipa("каˈва"), "kˈɑʋɑ");
        assert_eq!(word_ipa("заˈмок"), "zˈɑmɔk");
        assert_eq!(word_ipa("приˈвіт"), "prˈɪʋʲit");
    }

    #[test]
    fn phonemize_prepends_bos_and_appends_eos() {
        let p = phonemize("Каˈва!", None::<&fn(&str) -> Option<String>>).unwrap();
        assert_eq!(p.symbols[0], "<bos>");
        assert_eq!(p.symbols.last().unwrap(), "<eos>");
        assert_eq!(p.ids.len(), p.stress.len());
        assert!(p.ids.iter().all(|&id| (id as usize) < 116));
        assert!(p.stress.contains(&1));
    }

    #[test]
    fn single_letter_y_i_sounds_as_j_not_dropped() {
        // `й` — 2 байти UTF-8, але одне слово: не потрапляє до абревіатур і дає фонему `j`.
        let words = phrase_words("деˈрева й заˈліˈза,");
        assert_eq!(words.len(), 3);
        assert_eq!(words[1], vec![("j".to_string(), 0)]);
        let p = phonemize("деˈрева й заˈліˈза,", None::<&fn(&str) -> Option<String>>).unwrap();
        assert!(p.symbols.iter().any(|s| s == "j"), "{:?}", p.symbols);
    }
}
